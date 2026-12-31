//! CGRM-3D as a backpack: solid pieces and assemblies, what they weigh, whether they collide, and the files to make them.

use std::collections::HashMap;
use std::time::Duration;

use cgrm_3d::{build_scene, GeometryDiagnostics, Scene3DSpec};
use serde_json::{json, Map, Value};

use crate::backpack::{four, Answer, Backpack, Field, Refusal, Table, Tone, Values, View, Warning};
use crate::media::{file_name, keep, Kind};

const WORDS: &[&str] = &[
    "3d", "stl", "glb", "bracket", "flange", "brida", "spur gear", "engranaje", "heatsink", "heat sink", "disipador",
    "mm thick", "mm de grosor", "mm de espesor", "with a hole", "with holes", "through hole", "through-hole", "con un agujero",
    "con agujeros", "con un taladro", "con taladros", "bolt hole", "screw hole", "machined", "mecanizad", "assembly of", "ensamblaje",
    "bearing", "rodamiento", "center of mass of", "centro de masa de",
];

const GUIDE: &str = r##"Builds a solid in millimeters, with y up, and measures its volume, mass, balance and collisions. One command:
- one piece: {"op":"solid","title":"Plate","material":"aluminum_6061","root":{"op":"subtract","children":[{"op":"box","size":[60,8,40]},{"op":"cylinder","radius":5,"height":20}]}}
- several: "parts":[{"name":"base","material":"steel_304","root":{...}},{"name":"shaft","material":"brass","root":{...}}] instead of material and root.
Shapes: box size [x,y,z] | sphere radius | cylinder radius, height (along y) | cone radius_bottom, radius_top, height | torus major_radius, minor_radius | capsule radius, height | hex_prism radius, height | strut from, to, radius
They take translate [x,y,z] and rotate_deg [x,y,z]. Each is centered on its own middle.
Operations, with children: union | subtract (the first minus the rest, which must go right through) | intersect | polar_array count, array_radius, axis | linear_array count, step [x,y,z] | mirror axis | shell thickness
Materials: pla petg abs aluminum_6061 steel_304 titanium_ti64 copper brass carbon_fiber oak_wood glass water silicon
Use the measures of the question. A hole of diameter 10 has radius 5."##;

const USAGE: &str = r#"{"op":"solid","material":"pla","root":{"op":"subtract","children":[{"op":"box","size":[60,8,40]},{"op":"cylinder","radius":5,"height":20}]}}"#;

/// An assembly on a finer grid takes longer than anyone waits.
const FINEST_ASSEMBLY: u64 = 128;
/// A sheet with more boxes to change is not easier to use.
const MAX_FIELDS: usize = 24;

pub struct SolidPack;

impl Backpack for SolidPack {
    fn id(&self) -> &'static str {
        "solid"
    }

    fn name(&self) -> &'static str {
        "CGRM-3D"
    }

    fn ops(&self) -> &'static [&'static str] {
        &["solid"]
    }

    fn matches(&self, prompt: &str) -> bool {
        let low = prompt.to_lowercase();
        WORDS.iter().any(|w| low.contains(w))
    }

    fn guide(&self, _: &str) -> String {
        GUIDE.to_string()
    }

    fn time_limit(&self) -> Duration {
        Duration::from_secs(30)
    }

    fn run(&self, command: &Value) -> Result<Answer, Refusal> {
        let refuse = |error: String| Refusal { error, usage: Some(USAGE) };
        let mut fields = command.as_object().cloned().ok_or_else(|| refuse("The command is not an object.".into()))?;
        fields.remove("op");
        let mut warnings = Vec::new();
        if fields.contains_key("parts") && fields.get("resolution").and_then(Value::as_u64).is_some_and(|r| r > FINEST_ASSEMBLY) {
            fields.insert("resolution".into(), json!(FINEST_ASSEMBLY));
            warnings.push(Warning { key: "solid_grid", text: format!("The grid was lowered to {FINEST_ASSEMBLY}, the finest for several parts.") });
        }
        let spec: Scene3DSpec = serde_json::from_value(Value::Object(fields)).map_err(|e| refuse(e.to_string()))?;
        let built = build_scene(&spec, true).map_err(refuse)?;
        let d = &built.mesh.diagnostics;
        for text in &d.warnings {
            if warnings.iter().all(|w| w.text != *text) {
                warnings.push(Warning { key: "", text: text.clone() });
            }
        }

        let mut media: Vec<_> = built
            .studio_png
            .map(|png| keep(Kind::Picture, "solid_views", file_name(&spec.title, "png"), png))
            .into_iter()
            .collect();
        media.push(keep(Kind::File, "stl", file_name(&spec.title, "stl"), built.mesh.stl_bytes));
        media.push(keep(Kind::File, "glb", file_name(&spec.title, "glb"), built.mesh.glb_bytes));

        let collides = d.assembly.as_ref().is_some_and(|a| a.any_collision);
        let (verdict, says) = if collides {
            ("solid_collides", "The parts collide: two of them take up the same place.")
        } else {
            ("solid", "The solid was built, and these numbers were measured on its mesh.")
        };
        let mut result = result_of(d);
        result["verdict"] = json!(verdict);
        result["means"] = json!(says);
        result["warnings"] = warnings.iter().map(|w| w.text.as_str()).collect();
        let view = View {
            pack: "solid",
            verdict,
            says,
            detail: None,
            tone: match (collides, warnings.is_empty()) {
                (true, _) => Tone::Fails,
                (_, true) => Tone::Holds,
                _ => Tone::Unknown,
            },
            main: Some(("mass", four(d.estimated_mass_g).to_string(), "g")),
            fields: fields_of(command),
            values: vec![measured(d)],
            steps: Vec::new(),
            table: d.assembly.as_ref().map(|a| Table {
                label: "contacts",
                head: ["part", "part", "contact", "gap_mm"].map(String::from).to_vec(),
                rows: a
                    .interactions
                    .iter()
                    .map(|p| vec![p.part_a.clone(), p.part_b.clone(), p.status.to_lowercase(), p.min_signed_gap_mm.to_string()])
                    .collect(),
                total: a.interactions.len(),
            }),
            warnings,
            media,
            sha256: d.stl_sha256.clone(),
        };
        Ok(Answer { result, view })
    }
}

/// In kg m², a small piece has a tiny inertia, which is not zero.
fn inertia(value: f64) -> f64 {
    four(value * 1e9) / 1e9
}

fn result_of(d: &GeometryDiagnostics) -> Value {
    let mut out = json!({
        "ok": true,
        "kind": "solid",
        "volume": {"value": four(d.volume_cm3), "unit": "cm^3"},
        "mass": {"value": four(d.estimated_mass_g), "unit": "g"},
        "surface": {"value": four(d.surface_area_mm2), "unit": "mm^2"},
        "size_xyz": {"value": d.dimensions_mm.map(four), "unit": "mm"},
        "center_of_mass_xyz": {"value": d.center_of_mass_mm.map(four), "unit": "mm"},
        "inertia_xyz": {"value": d.inertia_diagonal_kg_m2.map(inertia), "unit": "kg*m^2"},
        "density_g_cm3": d.density_g_cm3,
        "closed": d.watertight,
        "pieces": d.connected_components,
        "volume_uncertainty_pct": d.volume_uncertainty_pct,
    });
    match &d.assembly {
        None => out["material"] = json!(d.material_name),
        Some(a) => {
            out["stands_without_falling"] = json!(a.tipping_stable);
            out["parts"] = a
                .parts
                .iter()
                .map(|p| json!({"name": p.name, "material": p.material.name, "mass": {"value": four(p.mass_g), "unit": "g"}, "volume": {"value": four(p.volume_cm3), "unit": "cm^3"}}))
                .collect();
            // Every pair of a large assembly would fill the memory of the model: the ones that matter are close.
            let near = a.interactions.iter().filter(|p| p.status != "CLEARANCE" || a.interactions.len() <= 6);
            out["contacts"] = near
                .take(12)
                .map(|p| json!({"parts": [p.part_a, p.part_b], "contact": p.status.to_lowercase(), "gap": {"value": p.min_signed_gap_mm, "unit": "mm"}}))
                .collect();
        }
    }
    out
}

fn measured(d: &GeometryDiagnostics) -> Values {
    let three = |v: [f64; 3], by: &str| v.map(|x| four(x).to_string()).join(by);
    let mut items = vec![
        ("mass".to_string(), format!("{} g", four(d.estimated_mass_g))),
        ("volume".into(), format!("{} cm³", four(d.volume_cm3))),
        ("size_xyz".into(), format!("{} mm", three(d.dimensions_mm, " × "))),
        ("center_of_mass".into(), format!("({}) mm", three(d.center_of_mass_mm, ", "))),
    ];
    match &d.assembly {
        None => items.push(("material".into(), d.material_name.replace('_', " "))),
        Some(a) => items.push(("stands".into(), a.tipping_stable.to_string())),
    }
    Values { label: "measured", items }
}

/// The measures of each shape, which the person can change to build the solid again.
fn fields_of(command: &Value) -> Vec<Field> {
    let mut out = Vec::new();
    match command["parts"].as_array() {
        Some(parts) => {
            for (i, part) in parts.iter().enumerate() {
                shape(&part["root"], format!("/parts/{i}/root"), part["name"].as_str().unwrap_or(""), &mut HashMap::new(), &mut out);
            }
        }
        None => shape(&command["root"], "/root".into(), "", &mut HashMap::new(), &mut out),
    }
    out.truncate(MAX_FIELDS);
    out
}

fn shape(node: &Value, path: String, part: &str, seen: &mut HashMap<String, usize>, out: &mut Vec<Field>) {
    const MEASURES: &[&str] = &[
        "radius", "radius_bottom", "radius_top", "major_radius", "minor_radius", "height", "thickness", "count", "array_radius",
    ];
    let Some(op) = node["op"].as_str() else { return };
    let measures = || node.as_object().into_iter().flat_map(Map::keys).any(|k| k == "size" || MEASURES.contains(&k.as_str()));
    if measures() {
        let n = seen.entry(op.to_string()).or_insert(0);
        *n += 1;
        let of = format!("{part} {} {n}", op.replace('_', " ")).trim().to_string();
        let mut add = |key: &str, label, v: &Value| {
            if let Some(n) = v.as_number() {
                out.push(Field { path: format!("{path}/{key}"), label, of: of.clone(), value: n.to_string(), number: true, tone: None });
            }
        };
        for (i, label) in ["size_x", "size_y", "size_z"].into_iter().enumerate() {
            add(&format!("size/{i}"), label, &node["size"][i]);
        }
        for key in MEASURES {
            add(key, *key, &node[*key]);
        }
    }
    for (i, child) in node["children"].as_array().into_iter().flatten().enumerate() {
        shape(child, format!("{path}/children/{i}"), part, seen, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plate() -> Value {
        json!({"op": "solid", "title": "Plate", "material": "aluminum_6061", "root": {"op": "subtract", "children": [
            {"op": "box", "size": [60, 8, 40]}, {"op": "cylinder", "radius": 5, "height": 20}
        ]}})
    }

    #[test]
    fn a_plate_weighs_what_its_formula_says() {
        let a = SolidPack.run(&plate()).unwrap_or_else(|r| panic!("{}", r.error));
        let volume = (60.0 * 8.0 * 40.0 - std::f64::consts::PI * 25.0 * 8.0) / 1000.0;
        let got = a.result["volume"]["value"].as_f64().unwrap();
        assert!((got / volume - 1.0).abs() < 0.03, "{got}, expected {volume}");
        assert_eq!(a.view.tone, Tone::Holds, "{:?}", a.view.warnings);
        assert_eq!(a.view.media.iter().map(|m| m.label).collect::<Vec<_>>(), ["solid_views", "stl", "glb"]);
        let fields: Vec<_> = a.view.fields.iter().map(|f| (f.of.as_str(), f.path.as_str())).collect();
        assert_eq!(fields[0], ("box 1", "/root/children/0/size/0"));
        assert_eq!(fields[3], ("cylinder 1", "/root/children/1/radius"));
        assert!(a.view.fields.iter().all(|f| plate().pointer(&f.path).is_some()));
    }

    #[test]
    fn parts_in_the_same_place_are_a_collision() {
        let part = |name: &str, x: f64| json!({"name": name, "material": "brass", "root": {"op": "sphere", "radius": 10, "translate": [x, 0, 0]}});
        let a = SolidPack.run(&json!({"op": "solid", "resolution": 200, "parts": [part("a", 0.0), part("b", 12.0)]})).unwrap_or_else(|r| panic!("{}", r.error));
        assert_eq!((a.view.verdict, a.view.tone), ("solid_collides", Tone::Fails));
        assert_eq!(a.view.table.unwrap().rows.len(), 1);
        assert!(a.view.warnings.iter().any(|w| w.key == "solid_grid"), "the lowered grid is told");
    }

    #[test]
    fn a_mistake_comes_back_with_the_right_form() {
        for wrong in [json!({"op": "solid"}), json!({"op": "solid", "root": {"op": "sphere", "diameter": 10}}), json!({"op": "solid", "root": {"op": "box", "size": [60, 0.01, 40]}})] {
            assert!(SolidPack.run(&wrong).unwrap_err().usage.is_some(), "{wrong}");
        }
    }

    #[test]
    fn only_a_question_about_pieces_needs_it() {
        assert!(SolidPack.matches("An aluminium plate, 8 mm thick, with a hole") && SolidPack.matches("Dibuja en 3D un engranaje"));
        assert!(!SolidPack.matches("A block of 20 g takes up 8 cm^3. Find its density."));
    }
}
