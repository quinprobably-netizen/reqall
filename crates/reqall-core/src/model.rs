//! The memory model. Times are Unix seconds.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Kind {
    Fact,
    Preference,
    Event,
    SourceNote,
    /// One live per session and scope: what the session worked on, for the next one.
    Handoff,
}

/// How far a memory is believed. Declared lowest first, so `Ord` ranks `Owner` highest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Trust {
    Web,
    LocalModel,
    #[serde(alias = "claude")]
    Agent,
    Owner,
}

impl Trust {
    /// Every level, lowest first.
    pub const ALL: [Trust; 4] = [Trust::Web, Trust::LocalModel, Trust::Agent, Trust::Owner];

    /// The name on the wire and in rendered memories: `web`, `local-model`, `agent` or `owner`.
    pub fn name(self) -> &'static str {
        match self {
            Trust::Web => "web",
            Trust::LocalModel => "local-model",
            Trust::Agent => "agent",
            Trust::Owner => "owner",
        }
    }
}

/// Maximum length of a principal identifier.
pub const MAX_PRINCIPAL_CHARS: usize = 64;

/// Why a string is not a valid [`Principal`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "invalid principal {raw:?}: must be 1..={MAX_PRINCIPAL_CHARS} lowercase ASCII chars [a-z0-9._-] starting with [a-z0-9]"
)]
pub struct PrincipalError {
    pub raw: String,
}

/// Names that say a model runs locally: it writes with [`Trust::LocalModel`] rather than
/// [`Trust::Agent`]. `local-` is for any other one: `reqall token add local-<name>`.
const LOCAL_MODEL_PREFIXES: &[&str] = &[
    "local-",
    "gpt-oss",
    "qwen",
    "llama",
    "codellama",
    "gemma",
    "mistral",
    "mixtral",
    "codestral",
    "devstral",
    "phi",
    "deepseek",
    "glm",
    "granite",
    "nemotron",
    "olmo",
    "smollm",
    "starcoder",
];

/// What stands before the `/` in the name of a model that a program on this machine runs.
const LOCAL_PROVIDERS: &[&str] = &[
    "local",
    "ollama",
    "lmstudio",
    "lm-studio",
    "llamacpp",
    "llama.cpp",
    "llama-cpp",
    "vllm",
    "mlx",
];

/// Who is writing: `owner`, a harness (`claude`, `codex`), or an individual model id
/// (`claude-opus-5-5`, `gpt-6.2-sol`, `gemini-4-neon`, ...).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Principal(String);

impl Principal {
    /// Parses and validates a principal name (`[a-z0-9][a-z0-9._-]{0,63}`).
    pub fn parse(raw: &str) -> Result<Principal, PrincipalError> {
        let bytes = raw.as_bytes();
        let valid = !bytes.is_empty()
            && bytes.len() <= MAX_PRINCIPAL_CHARS
            && (bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit())
            && bytes.iter().all(|b| {
                b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-')
            });
        if valid {
            Ok(Principal(raw.to_owned()))
        } else {
            Err(PrincipalError {
                raw: raw.to_owned(),
            })
        }
    }

    /// Normalizes a raw model identifier (such as `lab/qwen-9b-coder-mtp-q5_k_m` or
    /// `Gemini-4-Neon`) into a valid principal name, or `None` if nothing usable remains. A
    /// provider in front is dropped, and one that runs models on this machine is remembered as
    /// `local-`.
    pub fn from_model_name(raw: &str) -> Option<Principal> {
        let tail = raw.trim().rsplit('/').next().unwrap_or("").trim();
        if tail.is_empty() {
            return None;
        }
        let mut out = String::with_capacity(tail.len().min(MAX_PRINCIPAL_CHARS));
        let mut prev_dash = false;
        for ch in tail.chars() {
            let c = ch.to_ascii_lowercase();
            let mapped =
                if c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-') {
                    c
                } else {
                    '-'
                };
            if mapped == '-' && prev_dash {
                continue;
            }
            if out.is_empty() && !(mapped.is_ascii_lowercase() || mapped.is_ascii_digit()) {
                continue;
            }
            if out.len() >= MAX_PRINCIPAL_CHARS {
                break;
            }
            out.push(mapped);
            prev_dash = mapped == '-';
        }
        while out.ends_with(['-', '.', '_']) {
            out.pop();
        }
        let named = Principal::parse(&out).ok()?;
        let mut providers = raw.trim().split('/').rev().skip(1);
        let here =
            providers.any(|p| LOCAL_PROVIDERS.contains(&p.trim().to_ascii_lowercase().as_str()));
        if here && named.trust() != Trust::LocalModel {
            out.insert_str(0, "local-");
            out.truncate(MAX_PRINCIPAL_CHARS);
            return Principal::parse(&out).ok();
        }
        Some(named)
    }

    pub fn owner() -> Principal {
        Principal("owner".to_owned())
    }

    pub fn claude() -> Principal {
        Principal("claude".to_owned())
    }

    pub fn llama() -> Principal {
        Principal("llama".to_owned())
    }

    pub fn gemma() -> Principal {
        Principal("gemma".to_owned())
    }

    pub fn is_owner(&self) -> bool {
        self.0 == "owner"
    }

    /// The trust a principal's own words carry (before any downgrade for web content).
    pub fn trust(&self) -> Trust {
        if self.0 == "owner" {
            Trust::Owner
        } else if LOCAL_MODEL_PREFIXES
            .iter()
            .any(|p| self.0 == *p || self.0.starts_with(p))
        {
            Trust::LocalModel
        } else {
            Trust::Agent
        }
    }

    /// The name on the wire, in SQLite, and in the tokens file.
    pub fn name(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for Principal {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Principal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for Principal {
    type Err = PrincipalError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Principal::parse(s)
    }
}

impl Serialize for Principal {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for Principal {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Principal::parse(&s).map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Author {
    pub principal: Principal,
    pub machine: String,
    pub session: Option<String>,
}

/// A memory as submitted by a writer, before the store assigns an id, author and trust.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NewMemory {
    pub text: String,
    pub kind: Kind,
    pub tags: Vec<String>,
    pub scope: Option<String>,
    pub source: String,
    pub supersedes: Option<i64>,
    /// Visible only to the writing agent and the owner.
    #[serde(default)]
    pub private: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Memory {
    pub id: i64,
    pub text: String,
    pub kind: Kind,
    pub tags: Vec<String>,
    pub scope: Option<String>,
    pub author: Author,
    pub source: String,
    pub trust: Trust,
    pub created: i64,
    pub updated: i64,
    pub supersedes: Option<i64>,
    pub review_by: Option<i64>,
    pub deleted: bool,
    #[serde(default)]
    pub private: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name<T: Serialize>(v: T) -> String {
        serde_json::to_string(&v).unwrap()
    }

    #[test]
    fn a_model_that_runs_here_keeps_a_local_models_trust_under_any_name() {
        for (raw, name) in [
            ("ollama/my-finetune", "local-my-finetune"),
            ("local/claude-3", "local-claude-3"),
            ("lab/lmstudio/x", "local-x"),
            ("ollama/qwen-9b", "qwen-9b"),
            ("phi4", "phi4"),
            ("codestral", "codestral"),
        ] {
            let principal = Principal::from_model_name(raw).unwrap();
            assert_eq!(principal.name(), name);
            assert_eq!(principal.trust(), Trust::LocalModel, "{raw}");
        }
        let hosted = Principal::from_model_name("anthropic/claude-opus-5-5").unwrap();
        assert_eq!(hosted.name(), "claude-opus-5-5");
        assert_eq!(hosted.trust(), Trust::Agent);
    }

    #[test]
    fn serde_names_are_kebab_case() {
        assert_eq!(name(Kind::SourceNote), "\"source-note\"");
        assert_eq!(name(Trust::LocalModel), "\"local-model\"");
        assert_eq!(name(Trust::Agent), "\"agent\"");
        assert_eq!(name(Principal::llama()), "\"llama\"");
        assert_eq!(name(Principal::gemma()), "\"gemma\"");
        assert_eq!(name(Principal::owner()), "\"owner\"");
        assert_eq!(name(Principal::claude()), "\"claude\"");
        assert_eq!(
            name(Principal::parse("gpt-6.2-sol").unwrap()),
            "\"gpt-6.2-sol\""
        );
    }

    #[test]
    fn legacy_claude_trust_deserializes_as_agent() {
        let t: Trust = serde_json::from_str("\"claude\"").unwrap();
        assert_eq!(t, Trust::Agent);
        let t: Trust = serde_json::from_str("\"agent\"").unwrap();
        assert_eq!(t, Trust::Agent);
    }

    #[test]
    fn trust_orders_owner_over_agent_over_local_model_over_web() {
        assert!(Trust::Owner > Trust::Agent);
        assert!(Trust::Agent > Trust::LocalModel);
        assert!(Trust::LocalModel > Trust::Web);
    }

    #[test]
    fn all_trust_levels_are_listed_lowest_first() {
        assert!(Trust::ALL.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(Trust::ALL.len(), 4);
    }

    #[test]
    fn private_defaults_to_false_on_the_wire() {
        let json =
            r#"{"text":"t","kind":"fact","tags":[],"scope":null,"source":"s","supersedes":null}"#;
        let m: NewMemory = serde_json::from_str(json).unwrap();
        assert!(!m.private);
    }

    #[test]
    fn trust_names_match_serde() {
        for t in Trust::ALL {
            assert_eq!(name(t), format!("\"{}\"", t.name()));
        }
    }

    #[test]
    fn principal_names_match_serde() {
        for p in [
            Principal::owner(),
            Principal::claude(),
            Principal::llama(),
            Principal::gemma(),
            Principal::parse("gemini-4-neon").unwrap(),
            Principal::parse("gpt-6.2-sol").unwrap(),
            Principal::parse("claude-opus-5-5").unwrap(),
        ] {
            assert_eq!(name(&p), format!("\"{}\"", p.name()));
        }
    }

    #[test]
    fn local_aliases_do_not_gain_agent_trust() {
        for raw in ["lab/local-coder", "local-long", "Local-Qwen4"] {
            assert_eq!(
                Principal::from_model_name(raw).unwrap().trust(),
                Trust::LocalModel,
                "{raw}"
            );
        }
    }

    #[test]
    fn principals_map_to_trust() {
        assert_eq!(Principal::owner().trust(), Trust::Owner);
        assert_eq!(Principal::claude().trust(), Trust::Agent);
        assert_eq!(
            Principal::parse("claude-opus-5-5").unwrap().trust(),
            Trust::Agent
        );
        assert_eq!(
            Principal::parse("gpt-6.2-sol").unwrap().trust(),
            Trust::Agent
        );
        assert_eq!(
            Principal::parse("gemini-4-neon").unwrap().trust(),
            Trust::Agent
        );
        assert_eq!(Principal::llama().trust(), Trust::LocalModel);
        assert_eq!(Principal::gemma().trust(), Trust::LocalModel);
        assert_eq!(
            Principal::parse("local-2-mini").unwrap().trust(),
            Trust::LocalModel
        );
        assert_eq!(
            Principal::parse("qwen-9b-coder-mtp-q5_k_m")
                .unwrap()
                .trust(),
            Trust::LocalModel
        );
    }

    #[test]
    fn from_model_name_normalizes_provider_prefixes_and_case() {
        assert_eq!(
            Principal::from_model_name("lab/qwen-9b-coder-mtp-q5_k_m")
                .unwrap()
                .name(),
            "qwen-9b-coder-mtp-q5_k_m"
        );
        assert_eq!(
            Principal::from_model_name("Gemini-4-Neon").unwrap().name(),
            "gemini-4-neon"
        );
        assert_eq!(
            Principal::from_model_name("gpt-6.2-sol").unwrap().name(),
            "gpt-6.2-sol"
        );
        assert!(Principal::from_model_name("   ").is_none());
    }

    #[test]
    fn invalid_principals_are_refused() {
        for bad in ["", "Claude", "has space", "-dash", ".dot", "a/b", "a@b"] {
            assert!(Principal::parse(bad).is_err(), "expected err for {bad:?}");
        }
        let too_long = "a".repeat(MAX_PRINCIPAL_CHARS + 1);
        assert!(Principal::parse(&too_long).is_err());
    }

    #[test]
    fn open_weight_models_under_their_upstream_names_are_local_models() {
        for name in [
            "gpt-oss-20b",
            "qwen3.5-9b",
            "llama-3.3-70b",
            "gemma-3-12b",
            "mistral-small-4",
            "deepseek-r2",
        ] {
            assert_eq!(
                Principal::parse(name).unwrap().trust(),
                Trust::LocalModel,
                "{name}"
            );
        }
        // The vendors' own hosted models keep agent trust.
        for name in [
            "gpt-6.2-sol",
            "claude-opus-5-5",
            "gemini-4-neon",
            "grok-4.7",
            "codex",
        ] {
            assert_eq!(
                Principal::parse(name).unwrap().trust(),
                Trust::Agent,
                "{name}"
            );
        }
    }
}
