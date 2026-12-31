//! CGRM-Inverse as a backpack: what a program can read in a picture, for a model that only reads text.
//!
//! The person adds the picture to a question. Lab reads it before asking the model, which can't ask for one itself.

use std::fs;
use std::path::PathBuf;

use cgrm_inverse::analyze_image;
use cgrm_inverse::image_io::load_png_bytes;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::backpack::{Answer, Backpack, Refusal, Table, Tone, Values, View, Warning};
use crate::media::{keep, Kind};
use crate::storage::app_data_dir;

const MAX_BYTES: usize = 30 * 1024 * 1024;

fn path_of(id: &str) -> Option<PathBuf> {
    let known = id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit());
    known.then(|| app_data_dir().join("pictures").join(format!("{id}.png")))
}

/// Keeps a picture with the sheets, by its content, and gives the command that reads it.
pub fn store(png: &[u8]) -> Result<Value, String> {
    if png.len() > MAX_BYTES {
        return Err(format!("The picture is larger than {} MB.", MAX_BYTES / 1024 / 1024));
    }
    load_png_bytes(png)?;
    let id = format!("{:x}", Sha256::digest(png));
    let path = path_of(&id).ok_or("The picture has no name.")?;
    fs::create_dir_all(path.with_file_name("")).map_err(|e| format!("The picture can't be saved: {e}"))?;
    if !path.exists() {
        fs::write(&path, png).map_err(|e| format!("The picture can't be saved: {e}"))?;
    }
    Ok(json!({"op": "picture", "id": id}))
}

pub struct PicturePack;

impl Backpack for PicturePack {
    fn id(&self) -> &'static str {
        "picture"
    }

    fn name(&self) -> &'static str {
        "CGRM-Inverse"
    }

    fn ops(&self) -> &'static [&'static str] {
        &["picture"]
    }

    /// The picture is what asks for it, and no words of the question.
    fn matches(&self, _: &str) -> bool {
        false
    }

    fn guide(&self, _: &str) -> String {
        "Reads a picture that comes with the question. You can't ask for one: when there is one, it is already read in <picture>.".into()
    }

    fn run(&self, command: &Value) -> Result<Answer, Refusal> {
        let refuse = |error: String| Refusal { error, usage: None };
        let path = command["id"].as_str().and_then(path_of).ok_or_else(|| refuse("Only the person can add a picture to the question.".into()))?;
        let png = fs::read(path).map_err(|_| refuse("The picture of this question is no longer on this computer.".into()))?;
        let image = load_png_bytes(&png).map_err(refuse)?;
        let report = analyze_image(&image, "Picture", 320, 48, false).map_err(refuse)?.report;

        let clear = report.warnings.is_empty();
        let (verdict, says) = if clear {
            ("picture_clear", "A simple drawing: its shapes, colors and places were measured.")
        } else {
            ("picture_rough", "Only a rough reading: it may be a photo or have fine detail. Don't say that these shapes are what the picture shows.")
        };
        let regions = &report.semantic.regions;
        let result = json!({
            "ok": true,
            "kind": "picture",
            "verdict": verdict,
            "means": says,
            "warnings": report.warnings,
            "units": report.units,
            "size_px": report.source_dims,
            "colors_pct": report.palette,
            "background": report.semantic.background_hex,
            "shapes": regions.iter().map(|r| json!({
                "id": format!("R{}", r.id), "shape": r.shape_class, "color": r.color, "x": r.cx, "y": r.cy,
                "radius": [r.major_radius, r.minor_radius], "angle_deg": r.angle_deg, "area_pct": r.area_pct,
            })).collect::<Vec<_>>(),
            "relations": report.semantic.relations.iter().take(12).collect::<Vec<_>>(),
            "in_front": report.semantic.occlusions.iter().take(8).collect::<Vec<_>>(),
        });
        let [w, h] = report.source_dims;
        let view = View {
            pack: "picture",
            verdict,
            says,
            detail: None,
            tone: if clear { Tone::Holds } else { Tone::Unknown },
            main: None,
            fields: Vec::new(),
            values: vec![Values {
                label: "measured",
                items: vec![
                    ("size_px".into(), format!("{w} × {h} px")),
                    ("colors".into(), report.palette.iter().filter(|(_, share)| *share >= 1.0).map(|(c, share)| format!("{c} {share:.0} %")).collect::<Vec<_>>().join(", ")),
                ],
            }],
            steps: Vec::new(),
            table: (!regions.is_empty()).then(|| Table {
                label: "shapes",
                head: ["shape", "color", "x", "y", "area_pct"].map(String::from).to_vec(),
                rows: regions
                    .iter()
                    .map(|r| vec![r.shape_class.replace('_', " "), r.color.clone(), format!("{:.2}", r.cx), format!("{:.2}", r.cy), format!("{:.1}", r.area_pct)])
                    .collect(),
                total: report.semantic.region_count,
            }),
            warnings: report.warnings.iter().map(|text| Warning { key: "", text: text.clone() }).collect(),
            media: vec![keep(Kind::Picture, "your_picture", "picture.png".into(), png)],
            sha256: report.report_sha256.clone(),
        };
        Ok(Answer { result, view })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canvas_dsl::encode_png_rgba;

    fn disc() -> Vec<u8> {
        let side = 200u32;
        let mut rgba = Vec::new();
        for y in 0..side {
            for x in 0..side {
                let inside = (x as f64 - 100.0).hypot(y as f64 - 100.0) < 50.0;
                rgba.extend(if inside { [220, 40, 30, 255] } else { [255, 255, 255, 255] });
            }
        }
        encode_png_rgba(side, side, &rgba).unwrap()
    }

    #[test]
    fn a_red_disc_is_read_as_one() {
        let command = store(&disc()).unwrap();
        let a = PicturePack.run(&command).unwrap_or_else(|r| panic!("{}", r.error));
        let shape = &a.result["shapes"][0];
        assert_eq!(shape["shape"], "circle_disc", "{}", a.result);
        assert!((shape["radius"][0].as_f64().unwrap() - 0.5).abs() < 0.03, "{shape}");
        assert!(shape["x"].as_f64().unwrap().abs() < 0.03);
    }

    #[test]
    fn a_model_can_not_open_files() {
        for id in ["../config.json", "", "C:/Windows/win.ini"] {
            assert!(PicturePack.run(&json!({"op": "picture", "id": id})).is_err());
        }
        assert!(store(b"not a picture").is_err());
    }
}
