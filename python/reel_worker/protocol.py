from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

from reel_worker.acquisition import (
    AcquisitionError,
    DirectMediaProvider,
    InstagramAuthorizedProvider,
    LocalMediaProvider,
)
from reel_worker.answer_gen import (
    HostedAnswerProvider,
    LocalTextAnswerProvider,
    run_smoke_answer,
)
from reel_worker.asr import AsrEngine
from reel_worker.config import DeviceCapabilities, detect_device
from reel_worker.decoding import decode_candidates_and_audio
from reel_worker.embeddings import TextEmbedder
from reel_worker.fusion import parse_fused_output
from reel_worker.ocr import OcrEngine
from reel_worker.providers.hosted_vlm import HostedVlmProvider
from reel_worker.providers.local_vlm import LocalVlmProvider
from reel_worker.providers.smoke import (
    SMOKE_DIM,
    SMOKE_TEXT_MODEL,
    SMOKE_VISUAL_MODEL,
    deterministic_smoke_embedding,
    run_smoke_analysis,
)
from reel_worker.registry import load_model_registry
from reel_worker.reranker import CrossEncoderReranker, smoke_rerank
from reel_worker.sampling import select_keyframes
from reel_worker.schemas import (
    AcquiredMediaResult,
    CoverageReport,
    EmbeddingRecord,
    Evidence,
    Modality,
    ModalityState,
    ModalityStatuses,
    ModelVersions,
    QueryEmbeddingsResult,
    Segment,
    VideoMetrics,
    VideoRecord,
    VideoStatus,
    WORKER_PROTOCOL_VERSION,
    WorkerResponse,
)
from reel_worker.telemetry import StageTimer, get_peak_rss_mb, get_peak_vram_mb
from reel_worker.visual import VisualEncoder


class WorkerSession:
    def __init__(self) -> None:
        self.initialized = False
        self.profile = "smoke"
        self.device_caps: Optional[DeviceCapabilities] = None
        self.registry: dict[str, Any] = {}
        self.hosted_endpoint: Optional[str] = None
        self.hosted_model: Optional[str] = None
        self.asr_engine: Optional[AsrEngine] = None
        self.visual_encoder: Optional[VisualEncoder] = None
        self.ocr_engine: Optional[OcrEngine] = None
        self.text_embedder: Optional[TextEmbedder] = None
        self.local_vlm: Optional[LocalVlmProvider] = None
        self.hosted_vlm: Optional[HostedVlmProvider] = None
        self.reranker: Optional[CrossEncoderReranker] = None
        self.local_answer_gen: Optional[LocalTextAnswerProvider] = None
        self.hosted_answer_gen: Optional[HostedAnswerProvider] = None
        self.cold_load_ms: Optional[float] = None

    def handle_request(self, req: dict[str, Any]) -> WorkerResponse:
        req_id = str(req.get("request_id", ""))
        proto = int(req.get("protocol_version", 0))
        if proto != WORKER_PROTOCOL_VERSION:
            return WorkerResponse(
                request_id=req_id,
                ok=False,
                error_code="protocol_mismatch",
                error_message=f"expected protocol_version {WORKER_PROTOCOL_VERSION}, got {proto}",
            )

        op = req.get("op")
        try:
            if op == "ping":
                return WorkerResponse(request_id=req_id, ok=True)
            if op == "init":
                caps = self._init(req)
                return WorkerResponse(request_id=req_id, ok=True, capabilities=caps)
            if op == "acquire_media":
                acq = self._acquire_media(req)
                return WorkerResponse(request_id=req_id, ok=True, acquired_media=acq)
            if op == "analyze":
                rec = self._analyze(req)
                return WorkerResponse(request_id=req_id, ok=True, video_record=rec)
            if op == "embed_query":
                q_embs = self._embed_query(req)
                return WorkerResponse(request_id=req_id, ok=True, query_embeddings=q_embs)
            if op == "rerank":
                scores = self._rerank(req)
                return WorkerResponse(request_id=req_id, ok=True, rerank_scores=scores)
            if op == "generate_answer":
                ans = self._generate_answer(req)
                return WorkerResponse(request_id=req_id, ok=True, generated_answer=ans)
            if op == "shutdown":
                return WorkerResponse(request_id=req_id, ok=True)
            return WorkerResponse(
                request_id=req_id,
                ok=False,
                error_code="unknown_op",
                error_message=f"unknown op: {op}",
            )
        except AcquisitionError as exc:
            return WorkerResponse(
                request_id=req_id,
                ok=False,
                error_code=exc.code,
                error_message=exc.message,
            )
        except Exception as exc:
            return WorkerResponse(
                request_id=req_id,
                ok=False,
                error_code=type(exc).__name__,
                error_message=str(exc),
            )

    def _init(self, req: dict[str, Any]) -> dict[str, Any]:
        self.profile = str(req.get("profile", "smoke"))
        requested_device = str(req.get("device", "auto"))
        reg_path = str(req.get("model_registry_path", "configs/model-registry.toml"))
        self.registry = load_model_registry(reg_path)
        self.hosted_endpoint = req.get("hosted_endpoint")
        self.hosted_model = req.get("hosted_model")

        if self.profile == "smoke":
            if requested_device == "cuda":
                self.device_caps = detect_device("cuda")
            else:
                self.device_caps = detect_device("cpu")
            self.initialized = True
            return {
                "profile": self.profile,
                "synthetic": True,
                "resolved_device": self.device_caps.resolved_device,
                "cuda_verified": self.device_caps.cuda_verified,
            }

        require_cuda_vlm = self.profile == "local"
        self.device_caps = detect_device(requested_device, require_cuda_for_vlm=require_cuda_vlm)
        if self.profile == "local" and requested_device == "cuda" and not self.device_caps.cuda_verified:
            raise RuntimeError("CUDA requested for local profile but not verified")

        dev = self.device_caps.resolved_device
        asr_cfg = self.registry.get("asr", {})
        vis_cfg = self.registry.get("visual_encoder", {})
        vlm_cfg = self.registry.get("vlm", {})
        txt_cfg = self.registry.get("text_embedding", {})

        self.asr_engine = AsrEngine(asr_cfg.get("model_id", "Systran/faster-whisper-small"), dev)
        self.visual_encoder = VisualEncoder(
            vis_cfg.get("model_id", "google/siglip-base-patch16-224"),
            dev,
            trust_remote_code=bool(vis_cfg.get("trust_remote_code", False)),
        )
        self.ocr_engine = OcrEngine()
        self.text_embedder = TextEmbedder(
            txt_cfg.get("model_id", "intfloat/multilingual-e5-small"),
            dev,
            query_prefix=txt_cfg.get("query_prefix", "query: "),
            passage_prefix=txt_cfg.get("passage_prefix", "passage: "),
            trust_remote_code=bool(txt_cfg.get("trust_remote_code", False)),
        )

        rr_cfg = self.registry.get("reranker", {})
        ans_cfg = self.registry.get("answer_generator", {})
        self.reranker = CrossEncoderReranker(
            rr_cfg.get("model_id", "BAAI/bge-reranker-v2-m3"),
            dev,
            trust_remote_code=bool(rr_cfg.get("trust_remote_code", False)),
        )

        if self.profile == "local":
            if dev == "cuda":
                self.local_vlm = LocalVlmProvider(
                    vlm_cfg.get("model_id", "Qwen/Qwen2.5-VL-3B-Instruct"),
                    dev,
                    trust_remote_code=bool(vlm_cfg.get("trust_remote_code", False)),
                )
            self.local_answer_gen = LocalTextAnswerProvider(
                ans_cfg.get("model_id", "Qwen/Qwen2.5-3B-Instruct"),
                dev,
                trust_remote_code=bool(ans_cfg.get("trust_remote_code", False)),
            )
        elif self.profile == "hosted":
            self.hosted_vlm = HostedVlmProvider(self.hosted_endpoint, self.hosted_model)
            self.hosted_answer_gen = HostedAnswerProvider(self.hosted_endpoint, self.hosted_model)

        self.initialized = True
        return {
            "profile": self.profile,
            "synthetic": False,
            "resolved_device": self.device_caps.resolved_device,
            "cuda_verified": self.device_caps.cuda_verified,
            "gpu_name": self.device_caps.gpu_name,
            "diagnostic": self.device_caps.diagnostic,
        }

    def _acquire_media(self, req: dict[str, Any]) -> AcquiredMediaResult:
        source_url = str(req["source_url"])
        scratch_dir = Path(req["scratch_dir"])
        provider_name = str(req.get("provider", "disabled"))
        max_bytes = int(req.get("max_bytes", 150 * 1024 * 1024))
        max_duration_sec = int(req.get("max_duration_sec", 180))
        auth_basis = req.get("authorization_basis")

        ig_provider = InstagramAuthorizedProvider(enabled=(provider_name == "authorized-extractor"))
        direct_provider = DirectMediaProvider()
        local_provider = LocalMediaProvider()

        if ig_provider.supports(source_url):
            res = ig_provider.acquire(
                source_url,
                scratch_dir,
                max_bytes=max_bytes,
                max_duration_sec=max_duration_sec,
                authorization=auth_basis,
            )
        elif direct_provider.supports(source_url):
            res = direct_provider.acquire(
                source_url,
                scratch_dir,
                max_bytes=max_bytes,
                max_duration_sec=max_duration_sec,
                authorization=auth_basis,
            )
        elif local_provider.supports(source_url):
            res = local_provider.acquire(
                source_url,
                scratch_dir,
                max_bytes=max_bytes,
                max_duration_sec=max_duration_sec,
                authorization=auth_basis,
            )
        else:
            raise AcquisitionError("authorization_required", f"no acquisition provider supports '{source_url}'")

        return AcquiredMediaResult(
            local_path=str(res.local_path),
            sha256_hex=res.sha256_hex,
            size_bytes=res.size_bytes,
            title=res.title,
            source_id=res.source_id,
            acquisition_ms=res.acquisition_ms,
        )

    def _embed_query(self, req: dict[str, Any]) -> QueryEmbeddingsResult:
        if not self.initialized:
            raise RuntimeError("worker not initialized")
        query = str(req.get("query", ""))
        spaces = set(req.get("spaces") or ["text", "visual"])

        if self.profile == "smoke":
            return QueryEmbeddingsResult(
                text_embedding=deterministic_smoke_embedding(query) if "text" in spaces else None,
                text_model=SMOKE_TEXT_MODEL if "text" in spaces else None,
                visual_embedding=deterministic_smoke_embedding(query) if "visual" in spaces else None,
                visual_model=SMOKE_VISUAL_MODEL if "visual" in spaces else None,
            )

        # Notice: NEVER load VLM on search/embed_query!
        text_vec = None
        text_model = None
        vis_vec = None
        vis_model = None
        if "text" in spaces and self.text_embedder is not None:
            text_vec = self.text_embedder.encode_query(query)
            text_model = self.text_embedder.model_id
        if "visual" in spaces and self.visual_encoder is not None:
            vis_vec = self.visual_encoder.encode_text([query])[0]
            vis_model = self.visual_encoder.model_id
        return QueryEmbeddingsResult(
            text_embedding=text_vec,
            text_model=text_model,
            visual_embedding=vis_vec,
            visual_model=vis_model,
        )

    def _rerank(self, req: dict[str, Any]) -> list[Any]:
        if not self.initialized:
            raise RuntimeError("worker not initialized")
        query = str(req.get("query", ""))
        candidates = list(req.get("candidates") or [])
        top_k = int(req.get("top_k", 10))
        if self.profile == "smoke":
            return smoke_rerank(query, candidates, top_k)
        if self.reranker is None:
            raise RuntimeError("reranker not configured")
        return self.reranker.rerank(query, candidates, top_k)

    def _generate_answer(self, req: dict[str, Any]) -> Any:
        if not self.initialized:
            raise RuntimeError("worker not initialized")
        query = str(req.get("query", ""))
        context_items = list(req.get("context_items") or [])
        history = list(req.get("conversation_history") or [])
        max_new_tokens = int(req.get("max_new_tokens", 700))
        intent = str(req.get("intent", "concept_search"))

        if self.profile == "smoke":
            return run_smoke_answer(query, context_items, intent)
        if self.profile == "hosted" and self.hosted_answer_gen is not None:
            return self.hosted_answer_gen.generate(
                query, context_items, history, max_new_tokens, intent
            )
        if self.local_answer_gen is not None:
            return self.local_answer_gen.generate(
                query, context_items, history, max_new_tokens, intent
            )
        raise RuntimeError("no answer generator configured for current profile")

    def _analyze(self, req: dict[str, Any]) -> VideoRecord:
        if not self.initialized:
            raise RuntimeError("worker not initialized")
        if self.profile == "local" and self.local_vlm is None:
            raise RuntimeError(
                "Local VLM requires verified CUDA GPU; refusing silent CPU fallback. "
                "Use --profile smoke --device cpu for CPU wiring tests or --profile hosted."
            )
        video_id = str(req["video_id"])
        media_path = Path(req["media_path"])
        scratch_dir = Path(req["scratch_dir"])
        duration_ms = int(req["duration_ms"])
        source_url = req.get("source_url")
        platform = req.get("platform")
        source_id = req.get("source_id")
        title = req.get("title")
        content_hash = req.get("content_hash")
        has_audio = bool(req.get("has_audio", False))

        if self.profile == "smoke":
            return run_smoke_analysis(
                video_id=video_id,
                duration_ms=duration_ms,
                source_url=source_url,
                platform=platform,
                source_id=source_id,
                title=title,
                content_hash=content_hash,
                has_audio=has_audio,
            )

        assert self.device_caps is not None
        timer = StageTimer(cuda_sync=self.device_caps.cuda_verified)
        cold_t0 = time.monotonic() if self.cold_load_ms is None else None

        with timer.stage("decode"):
            dec = decode_candidates_and_audio(media_path, scratch_dir, duration_ms, has_audio)

        evidence: list[Evidence] = []
        mod_status = ModalityStatuses()

        # ASR
        asr_res = None
        if self.asr_engine is not None:
            with timer.stage("asr"):
                asr_res = self.asr_engine.transcribe(dec.audio_wav_path, duration_ms)
            if asr_res.skipped_reason:
                mod_status.speech = ModalityState.SKIPPED
            else:
                mod_status.speech = ModalityState.OK
                for idx, s in enumerate(asr_res.segments):
                    evidence.append(
                        Evidence(
                            id=f"ev_asr_{idx}",
                            modality=Modality.SPEECH,
                            start_ms=s.start_ms,
                            end_ms=s.end_ms,
                            text=s.text,
                            confidence=s.confidence,
                            language=asr_res.language,
                        )
                    )

        # Visual embeddings on candidates
        cand_embs: list[list[float]] = []
        if self.visual_encoder is not None and dec.candidates:
            with timer.stage("visual_encode"):
                cand_embs = self.visual_encoder.encode_images([c.image for c in dec.candidates])
            mod_status.visual = ModalityState.OK
            mod_status.visual_embedding = ModalityState.OK

        # OCR on broader candidates before final dedup (every 2nd candidate or scene-change)
        ocr_dets = []
        text_change_indices: set[int] = set()
        if self.ocr_engine is not None and dec.candidates:
            with timer.stage("ocr"):
                scan_indices = [
                    i for i, c in enumerate(dec.candidates) if i % 2 == 0 or c.change_score >= 0.18
                ]
                scan_frames = [dec.candidates[i] for i in scan_indices]
                ocr_dets = self.ocr_engine.detect_frames(scan_frames)
            mod_status.ocr = ModalityState.OK
            prev_texts: set[str] = set()
            by_frame: dict[str, set[str]] = {}
            for d in ocr_dets:
                by_frame.setdefault(d.frame_id, set()).add(d.normalized_text)
            for i in scan_indices:
                fid = dec.candidates[i].frame_id
                cur = by_frame.get(fid, set())
                if cur and cur != prev_texts:
                    text_change_indices.add(i)
                    prev_texts = cur

            for idx, d in enumerate(ocr_dets):
                evidence.append(
                    Evidence(
                        id=f"ev_ocr_{idx}",
                        modality=Modality.OCR,
                        start_ms=d.timestamp_ms,
                        end_ms=min(duration_ms, d.timestamp_ms + 500),
                        text=d.text,
                        bbox=d.bbox,
                        confidence=d.confidence,
                        frame_id=d.frame_id,
                    )
                )

        # Selection
        with timer.stage("selection"):
            selected, reasons_count = select_keyframes(
                timestamps_ms=[c.timestamp_ms for c in dec.candidates],
                embeddings=cand_embs,
                change_scores=[c.change_score for c in dec.candidates],
                text_change_indices=text_change_indices,
                duration_ms=duration_ms,
            )

        selected_keyframes = [
            (dec.candidates[s.index].timestamp_ms, dec.candidates[s.index].frame_id, dec.candidates[s.index].image)
            for s in selected
        ]

        # Multimodal fusion
        asr_lines = [f"[{e.start_ms}-{e.end_ms}ms] {e.text}" for e in evidence if e.modality == Modality.SPEECH]
        ocr_lines = [f"[{e.start_ms}ms] {e.text}" for e in evidence if e.modality == Modality.OCR]
        valid_ev_ids = {e.id for e in evidence}

        raw_fused: dict[str, Any] = {}
        status = VideoStatus.COMPLETE
        status_reason: Optional[str] = None
        try:
            with timer.stage("fusion"):
                if self.local_vlm is not None:
                    raw_fused = self.local_vlm.reason(selected_keyframes, asr_lines, ocr_lines, duration_ms)
                elif self.hosted_vlm is not None:
                    raw_fused = self.hosted_vlm.reason(asr_lines, ocr_lines, duration_ms)
            mod_status.fusion = ModalityState.OK
        except Exception as exc:
            mod_status.fusion = ModalityState.FAILED
            status = VideoStatus.PARTIAL
            status_reason = f"fusion failed: {exc}"

        summary, topics, entities, takeaways, recs, uncertainties = parse_fused_output(raw_fused, valid_ev_ids)

        # Build segments around selected keyframes
        segments: list[Segment] = []
        for idx, s in enumerate(selected):
            cf = dec.candidates[s.index]
            next_ts = (
                dec.candidates[selected[idx + 1].index].timestamp_ms
                if idx + 1 < len(selected)
                else duration_ms
            )
            seg_evs = [
                e.id
                for e in evidence
                if e.start_ms is not None and cf.timestamp_ms <= e.start_ms <= next_ts
            ]
            seg_ocr = [e.text for e in evidence if e.id in seg_evs and e.modality == Modality.OCR]
            seg_asr = " ".join(e.text for e in evidence if e.id in seg_evs and e.modality == Modality.SPEECH)
            segments.append(
                Segment(
                    segment_id=f"seg_{idx + 1}",
                    start_ms=cf.timestamp_ms,
                    end_ms=max(cf.timestamp_ms, next_ts),
                    transcript=seg_asr,
                    ocr_text=seg_ocr,
                    visual_description=f"Keyframe {cf.frame_id} ({s.reason})",
                    frame_ids=[cf.frame_id],
                    evidence_ids=seg_evs,
                )
            )

        # Embeddings
        embeddings: list[EmbeddingRecord] = []
        for s in selected:
            if cand_embs:
                cf = dec.candidates[s.index]
                embeddings.append(
                    EmbeddingRecord(
                        target_id=cf.frame_id,
                        target_type="frame",
                        space="visual",
                        model_version=self.visual_encoder.model_id if self.visual_encoder else "unknown",
                        start_ms=cf.timestamp_ms,
                        end_ms=min(duration_ms, cf.timestamp_ms + 500),
                        vector=cand_embs[s.index],
                    )
                )

        if self.text_embedder is not None:
            with timer.stage("text_embedding"):
                passages = [summary or "video"] + [seg.transcript or seg.visual_description for seg in segments]
                tvecs = self.text_embedder.encode_passages(passages)
                embeddings.append(
                    EmbeddingRecord(
                        target_id="summary",
                        target_type="summary",
                        space="text",
                        model_version=self.text_embedder.model_id,
                        vector=tvecs[0],
                    )
                )
                for seg, vec in zip(segments, tvecs[1:]):
                    embeddings.append(
                        EmbeddingRecord(
                            target_id=seg.segment_id,
                            target_type="segment",
                            space="text",
                            model_version=self.text_embedder.model_id,
                            start_ms=seg.start_ms,
                            end_ms=seg.end_ms,
                            vector=vec,
                        )
                    )
            mod_status.text_embedding = ModalityState.OK

        if cold_t0 is not None:
            self.cold_load_ms = (time.monotonic() - cold_t0) * 1000.0

        return VideoRecord(
            video_id=video_id,
            source_url=source_url,
            platform=platform,
            source_id=source_id,
            title=title,
            content_hash=content_hash,
            duration_ms=duration_ms,
            status=status,
            status_reason=status_reason,
            language=asr_res.language if asr_res else None,
            modality_statuses=mod_status,
            summary=summary,
            topics=topics,
            key_takeaways=takeaways,
            entities=entities,
            segments=segments,
            recommendations=recs,
            evidence=evidence,
            uncertainties=uncertainties,
            coverage=CoverageReport(
                candidate_frames=len(dec.candidates),
                selected_frames=len(selected),
                ocr_frames_scanned=len(text_change_indices),
                selection_reasons=reasons_count,
                truncated=dec.truncated,
                omissions=dec.omissions,
            ),
            model_versions=ModelVersions(
                profile=self.profile,
                synthetic=False,
                asr_model=asr_res.model_id if asr_res else None,
                visual_encoder=self.visual_encoder.model_id if self.visual_encoder else None,
                ocr_backend=self.ocr_engine.backend_name if self.ocr_engine else None,
                vlm_model=self.local_vlm.model_id if self.local_vlm else (self.hosted_model if self.hosted_vlm else None),
                text_embedding_model=self.text_embedder.model_id if self.text_embedder else None,
                text_embedding_dim=len(embeddings[-1].vector) if embeddings and self.text_embedder else None,
                visual_embedding_dim=len(cand_embs[0]) if cand_embs else None,
            ),
            metrics=VideoMetrics(
                stage_durations_ms=timer.durations_ms,
                cold_model_load_ms=self.cold_load_ms,
                peak_rss_mb=get_peak_rss_mb(),
                peak_vram_mb=get_peak_vram_mb(),
                device_used=self.device_caps.resolved_device,
                precision=self.device_caps.precision,
            ),
            embeddings=embeddings,
        )
