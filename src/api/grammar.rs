#![allow(dead_code)]

use candle_core::{Result, Tensor};

#[derive(Default, Clone)]
#[allow(dead_code)]
pub enum GrammarConstraint {
    #[default]
    None,
    /// Reserved for a future tokenizer-aware JSON grammar. The API rejects
    /// this constraint until a real grammar backend exists.
    Json,
    /// Reserved for a future regex DFA. The API rejects this constraint until
    /// a real tokenizer-aware DFA exists.
    Regex(String),
}

#[derive(Default)]
#[allow(dead_code)]
pub struct GrammarState {
    pub stack: Vec<String>,
    pub current_text: String,
}

#[allow(dead_code)]
pub struct GrammarLogitsProcessor {
    pub constraint: GrammarConstraint,
    pub state: GrammarState,
}

impl GrammarLogitsProcessor {
    pub fn new(constraint: GrammarConstraint) -> Self {
        Self {
            constraint,
            state: GrammarState::default(),
        }
    }

    /// Applies a token mask for supported constraints. JSON and regex are not
    /// implemented yet and return an explicit error rather than silently
    /// accepting invalid output.
    pub fn apply_grammar_mask(&mut self, logits: &Tensor, _vocab_size: usize) -> Result<Tensor> {
        match &self.constraint {
            GrammarConstraint::None => Ok(logits.clone()),
            GrammarConstraint::Json => Err(candle_core::Error::Msg(
                "JSON grammar constraints are not implemented".to_string(),
            )),
            GrammarConstraint::Regex(_) => Err(candle_core::Error::Msg(
                "regex grammar constraints are not implemented".to_string(),
            )),
        }
    }

    pub fn advance(&mut self, token_text: &str) {
        self.state.current_text.push_str(token_text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn json_constraint_is_rejected_until_implemented() {
        let mut proc = GrammarLogitsProcessor::new(GrammarConstraint::Json);
        let logits = Tensor::zeros((16,), candle_core::DType::F32, &Device::Cpu).unwrap();
        assert!(proc.apply_grammar_mask(&logits, 16).is_err());
    }

    #[test]
    fn regex_constraint_is_rejected_until_implemented() {
        let mut proc = GrammarLogitsProcessor::new(GrammarConstraint::Regex("a+".to_string()));
        let logits = Tensor::zeros((16,), candle_core::DType::F32, &Device::Cpu).unwrap();
        assert!(proc.apply_grammar_mask(&logits, 16).is_err());
    }

    #[test]
    fn none_constraint_passes_all_tokens() {
        let mut proc = GrammarLogitsProcessor::new(GrammarConstraint::None);
        let logits = Tensor::zeros((8,), candle_core::DType::F32, &Device::Cpu).unwrap();
        let masked = proc.apply_grammar_mask(&logits, 8).unwrap();
        let vals: Vec<f32> = masked.to_vec1().unwrap();
        assert!(vals.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn advance_appends_text() {
        let mut proc = GrammarLogitsProcessor::new(GrammarConstraint::Json);
        proc.advance("hello");
        proc.advance(" world");
        assert_eq!(proc.state.current_text, "hello world");
    }
}
