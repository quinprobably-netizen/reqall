//! Compact only after the hive has selected and budgeted hits. The returned
//! identities, rank order and the full-turn lookup are independent of display.
use reqall_core::{SessionHit, render_sessions};
use std::collections::{HashMap, HashSet};

fn words(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
}

pub(crate) fn render(mut hits: Vec<SessionHit>, query: &str, full: bool) -> String {
    if full || query.len() > 4096 {
        return render_sessions(&hits);
    }
    let terms: HashSet<_> = words(query).collect();
    let phrases: Vec<_> = query
        .split('"')
        .skip(1)
        .step_by(2)
        .filter(|p| !p.trim().is_empty())
        .collect();
    let mut clipped = false;
    for hit in &mut hits {
        if let Some(short) = excerpt(&hit.text, &terms, &phrases) {
            hit.text = short;
            clipped = true;
        }
    }
    let mut out = render_sessions(&hits);
    if clipped {
        out.push_str(
            "\n\n… marks cuts. Use session_turn or reqall session-turn for the source turn.",
        );
    }
    out
}

fn excerpt(text: &str, terms: &HashSet<String>, phrases: &[&str]) -> Option<String> {
    const CONTEXT: usize = 100;
    let chars: Vec<_> = text.chars().collect();
    if chars.len() <= 2 * CONTEXT {
        return None;
    }
    // The latest occurrence of each matched word bounds the tightest window
    // ending here. Reset the best span when a new distinct word appears.
    let mut latest = HashMap::new();
    let mut best = 0..chars.len();
    let mut i = 0;
    while i < chars.len() {
        if !chars[i].is_alphanumeric() {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && chars[i].is_alphanumeric() {
            i += 1;
        }
        let word = chars[start..i].iter().collect::<String>().to_lowercase();
        if terms.contains(&word) {
            let new = latest.insert(word, start).is_none();
            let lo = *latest.values().min().unwrap();
            if new || i - lo < best.len() {
                best = lo..i;
            }
        }
    }
    let mut lo = best.start.saturating_sub(CONTEXT);
    let mut hi = (best.end + CONTEXT).min(chars.len());
    // Keep words, paths and identifiers whole.
    while lo > 0 && !chars[lo - 1].is_whitespace() {
        lo -= 1;
    }
    while hi < chars.len() && !chars[hi].is_whitespace() {
        hi += 1;
    }
    if hi - lo + 2 >= chars.len() {
        return None;
    }
    let mut out = String::new();
    if lo > 0 {
        out.push('…');
    }
    out.extend(&chars[lo..hi]);
    if hi < chars.len() {
        out.push('…');
    }
    if !phrases.is_empty() {
        let before: Vec<_> = words(text).collect();
        let after: Vec<_> = words(&out).collect();
        for literal in phrases {
            // Punctuation matters in commands even when tokenization drops it.
            if text.contains(literal) && !out.contains(literal) {
                return None;
            }
            let p = words(literal).collect::<Vec<_>>();
            if !p.is_empty()
                && before.windows(p.len()).any(|w| w == p)
                && !after.windows(p.len()).any(|w| w == p)
            {
                return None;
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_terms_cannot_hide_a_quoted_match() {
        let text = format!("red / green {} red green", "x ".repeat(200));
        let terms = words("red green").collect();
        let result = excerpt(&text, &terms, &["red / green"]);
        assert!(result.as_deref().unwrap_or(&text).contains("red / green"));
        assert!(excerpt(&text, &HashSet::new(), &[]).is_none());
    }
}
