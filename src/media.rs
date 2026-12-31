//! The sounds, pictures and files of the open sheets.
//!
//! They are never stored: the engines make them again from the commands. The window asks for each one by the SHA-256 of
//! its content, so a sheet doesn't carry megabytes that nobody looks at.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use serde::Serialize;
use sha2::{Digest, Sha256};

/// The oldest ones go away when all of them together are larger than this.
const ROOM: usize = 192 * 1024 * 1024;

static KEPT: Mutex<VecDeque<(String, Arc<Vec<u8>>)>> = Mutex::new(VecDeque::new());

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Sound,
    Picture,
    File,
}

#[derive(Debug, Clone, Serialize)]
pub struct Media {
    pub kind: Kind,
    /// A key that the window translates.
    pub label: &'static str,
    /// The name to save it with.
    pub name: String,
    pub id: String,
}

pub fn keep(kind: Kind, label: &'static str, name: String, bytes: Vec<u8>) -> Media {
    let id = format!("{:x}", Sha256::digest(&bytes));
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    kept.retain(|(k, _)| *k != id);
    kept.push_back((id.clone(), Arc::new(bytes)));
    let mut total: usize = kept.iter().map(|(_, b)| b.len()).sum();
    while total > ROOM && kept.len() > 1 {
        if let Some((_, old)) = kept.pop_front() {
            total -= old.len();
        }
    }
    Media { kind, label, name, id }
}

pub fn get(id: &str) -> Result<Arc<Vec<u8>>, String> {
    let kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    kept.iter().find(|(k, _)| k == id).map(|(_, b)| Arc::clone(b)).ok_or_else(|| "Open the sheet again to have this file.".into())
}

/// A file name made from a title that a model wrote.
pub fn file_name(title: &str, extension: &str) -> String {
    let mut name = String::new();
    for c in title.to_lowercase().chars() {
        if c.is_alphanumeric() {
            name.push(c);
        } else if !name.is_empty() && !name.ends_with('-') {
            name.push('-');
        }
    }
    let name: String = name.chars().take(48).collect();
    let name = name.trim_matches('-');
    format!("{}.{extension}", if name.is_empty() { "cgrm" } else { name })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_kept_comes_back_by_its_content() {
        let a = keep(Kind::File, "stl", "a.stl".into(), vec![1, 2, 3]);
        let b = keep(Kind::File, "stl", "b.stl".into(), vec![1, 2, 3]);
        assert_eq!(a.id, b.id);
        assert_eq!(*get(&a.id).unwrap(), vec![1, 2, 3]);
        assert!(get("nothing").is_err());
    }

    #[test]
    fn a_title_is_never_a_path() {
        assert_eq!(file_name("../../Plate, 4 holes!", "stl"), "plate-4-holes.stl");
        assert_eq!(file_name("///", "wav"), "cgrm.wav");
    }
}
