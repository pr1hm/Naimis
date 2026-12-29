use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ExitCode {
    Success = 0,
    FatalError = 1,
    PartialOrFailed = 2,
    Interrupted = 130,
}

impl ExitCode {
    pub fn as_i32(self) -> i32 {
        self as i32
    }
}

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("configuration error: {0}")]
    Config(String),

    #[error("input parse error: {0}")]
    InputParse(String),

    #[error("manifest error: {0}")]
    Manifest(String),

    #[error("source resolution error: {0}")]
    SourceResolution(String),

    #[error("unsafe or disallowed URL: {0}")]
    UnsafeUrl(String),

    #[error("network fetch error: {0}")]
    Fetch(String),

    #[error("media validation error: {0}")]
    MediaValidation(String),

    #[error("media tool error: {0}")]
    MediaTool(String),

    #[error("worker protocol error: {0}")]
    WorkerProtocol(String),

    #[error("worker execution error: {0}")]
    WorkerExecution(String),

    #[error("schema validation error: {0}")]
    SchemaValidation(String),

    #[error("database error: {0}")]
    Database(String),

    #[error("retrieval error: {0}")]
    Retrieval(String),

    #[error("interrupted by signal")]
    Interrupted,

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, EngineError>;
