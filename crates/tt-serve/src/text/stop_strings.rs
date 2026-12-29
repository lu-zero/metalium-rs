//! OpenAI's `stop` strings.

/// OpenAI's `stop` strings over a reply's content as it streams: text is given out once no stop
/// string can begin in it, and the reply ends where the first one is found (the string left out).
#[derive(Default)]
pub struct StopStrings {
    stops: Vec<String>,
    held: String,
    hit: Option<String>,
}

impl StopStrings {
    pub fn new(stops: Vec<String>) -> Self {
        StopStrings {
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            held: String::new(),
            hit: None,
        }
    }

    /// The stop string that ended the reply, if one has.
    pub fn hit(&self) -> Option<&str> {
        self.hit.as_deref()
    }

    /// The text that can be given out after `s`, and whether a stop string ended the reply.
    pub fn push(&mut self, s: &str) -> (String, bool) {
        self.held.push_str(s);
        let found = self
            .stops
            .iter()
            .filter_map(|t| Some((self.held.find(t)?, t)));
        if let Some((at, t)) = found.min_by_key(|&(at, _)| at) {
            self.hit = Some(t.clone());
            let out = self.held[..at].to_owned();
            self.held.clear();
            return (out, true);
        }
        // Hold back the longest tail that begins some stop string.
        let keep = self
            .stops
            .iter()
            .flat_map(|t| {
                (1..t.len())
                    .filter(|&n| t.is_char_boundary(n))
                    .filter(|&n| self.held.ends_with(&t[..n]))
                    .max()
            })
            .max()
            .unwrap_or(0);
        let cut = self.held.len() - keep;
        let out = self.held[..cut].to_owned();
        self.held.drain(..cut);
        (out, false)
    }

    /// What is held back, at the reply's end.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_strings_hold_back_what_may_begin_one() {
        let mut s = StopStrings::new(vec!["\nUser:".into(), "END".into()]);
        assert_eq!(s.push("Hello"), ("Hello".into(), false));
        assert_eq!(s.push(" there\n"), (" there".into(), false));
        assert_eq!(s.push("Us"), ("".into(), false));
        assert_eq!(s.push("ually"), ("\nUsually".into(), false));
        assert_eq!(s.push(" E"), (" ".into(), false));
        assert_eq!(s.push("NDING"), ("".into(), true));
        let mut s = StopStrings::new(vec!["\n\n".into()]);
        assert_eq!(s.push("a\n"), ("a".into(), false));
        assert_eq!(s.finish(), "\n");
    }
}
