use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryIntent {
    EntityLookup,
    VisualMemory,
    Procedural,
    Comparative,
    Aggregation,
    ConceptSearch,
}

impl QueryIntent {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::EntityLookup => "entity_lookup",
            Self::VisualMemory => "visual_memory",
            Self::Procedural => "procedural",
            Self::Comparative => "comparative",
            Self::Aggregation => "aggregation",
            Self::ConceptSearch => "concept_search",
        }
    }
}

#[derive(Debug, Clone)]
pub struct QueryPlan {
    pub original_query: String,
    pub normalized_query: String,
    pub intent: QueryIntent,
    pub exact_tokens: Vec<String>,
    pub is_broad_or_compare: bool,
    pub per_channel_limit: usize,
}

pub fn plan_query(query: &str, top_k: usize) -> QueryPlan {
    let trimmed = query.trim();
    let lower = trimmed.to_ascii_lowercase();

    let exact_tokens: Vec<String> = trimmed
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | '?' | '!' | '"' | '\'' | '(' | ')'))
        .filter(|t| !t.is_empty())
        .filter(|t| {
            let has_digit = t.chars().any(|c| c.is_ascii_digit());
            let has_hyphen = t.contains('-');
            let is_acronyms = t.len() >= 2
                && t.chars()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
            has_digit || has_hyphen || is_acronyms
        })
        .map(|s| s.to_string())
        .collect();

    let intent = if contains_any(
        &lower,
        &["compare", "difference", "versus", " vs ", "better than"],
    ) {
        QueryIntent::Comparative
    } else if contains_any(&lower, &["all ", "list ", "how many", "count ", "every "]) {
        QueryIntent::Aggregation
    } else if contains_any(
        &lower,
        &[
            "how to",
            "steps",
            "tutorial",
            "recipe",
            "guide",
            "instructions",
        ],
    ) {
        QueryIntent::Procedural
    } else if !exact_tokens.is_empty()
        || contains_any(
            &lower,
            &[
                "model",
                "product",
                "brand",
                "microphone",
                "mic",
                "headphones",
                "camera",
            ],
        )
    {
        QueryIntent::EntityLookup
    } else if contains_any(
        &lower,
        &[
            "wearing",
            "outfit",
            "jacket",
            "trousers",
            "color",
            "look like",
            "visual",
            "seen",
        ],
    ) {
        QueryIntent::VisualMemory
    } else {
        QueryIntent::ConceptSearch
    };

    let is_broad_or_compare = matches!(intent, QueryIntent::Comparative | QueryIntent::Aggregation);
    let per_channel_limit = (top_k * 5).clamp(30, 60);

    QueryPlan {
        original_query: trimmed.to_string(),
        normalized_query: lower,
        intent,
        exact_tokens,
        is_broad_or_compare,
        per_channel_limit,
    }
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}
