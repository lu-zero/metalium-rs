use burn_tt::{LayoutSpec, Topology, TtDevice};
use tt_models::parallel::partition_layers;
use tt_models::qwen4::QWEN4_35B_A3B;

use super::*;

#[test]
fn names_round_trip() {
    for m in Model::ALL {
        assert_eq!(Model::from_name(m.name()), Some(m));
    }
    assert_eq!(Model::from_name("gpt-4"), None);
}

#[test]
fn inkling_s_bfp8_experts_on_one_card_are_refused_by_name() {
    let config = EngineConfig {
        model: Model::Inkling2Mini,
        layout: LayoutSpec::single(0),
        max_len: 512,
        chunks: None,
        experts: Format::Bfp8,
        quantized: None,
        slots: 1,
        policy: Policy::default(),
        keep: None,
        keep_host: None,
        guess: None,
    };
    assert!(config.check().unwrap_err().contains("two cards"));
    let two = EngineConfig {
        layout: LayoutSpec::parse("tp:0,1").unwrap(),
        ..config
    };
    assert!(two.check().is_ok());
}

#[test]
fn quantized_weights_are_refused_where_they_are_not_the_model_s() {
    let dir = std::env::temp_dir().join(format!("tt-serve-quantized-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = |model: Model| EngineConfig {
        model,
        layout: model.default_layout(),
        max_len: model.default_max_len(),
        chunks: None,
        experts: Format::Bfp8,
        quantized: Some(dir.clone()),
        slots: model.default_slots(),
        policy: Policy::default(),
        keep: None,
        keep_host: None,
        guess: None,
    };
    let glimmer = config(Model::MuseGlimmer1_5);
    assert!(glimmer.check().unwrap_err().contains(QuantManifest::FILE));
    let mut manifest = QuantManifest {
        format_version: QuantManifest::VERSION,
        base_model: "smollm2-1.7b-instruct".into(),
        calibration: String::new(),
        formats: Default::default(),
        goal: None,
        kept: None,
    };
    manifest.write(&dir).unwrap();
    assert!(glimmer.check().unwrap_err().contains("smollm2"));
    manifest.base_model = Model::MuseGlimmer1_5.name().into();
    manifest.write(&dir).unwrap();
    assert_eq!(glimmer.quantized().unwrap(), Some(manifest));
    glimmer.check().unwrap();
    let other = config(Model::Qwen4_35bA3b).check().unwrap_err();
    assert!(other.contains("not qwen4-35b-a3b"), "{other}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_context_is_whole_chunks_and_within_the_model_s() {
    let config = |model: Model, max_len, chunks: Option<Vec<usize>>| {
        EngineConfig {
            model,
            layout: model.default_layout(),
            max_len,
            chunks,
            experts: Format::Bfp4,
            quantized: None,
            slots: model.default_slots(),
            policy: Policy::default(),
            keep: None,
            keep_host: None,
            guess: model.blocks().first().copied(),
        }
        .with_whole_chunks()
    };
    let qwen4 = |n| config(Model::Qwen4_35bA3b, n, Some(vec![64, 1024, 256]));
    assert_eq!(qwen4(9216).max_len, 9216);
    assert_eq!(qwen4(10_000).max_len, 10_240);
    assert!(qwen4(1 << 20).check().is_ok());
    assert!(qwen4((1 << 20) + 1)
        .check()
        .unwrap_err()
        .contains("1048576"));
    assert!(qwen4(0).check().is_err());
    // Up from the longest passes it: down.
    let glimmer = |n| config(Model::MuseGlimmer1_5, n, Some(vec![128, 960]));
    assert_eq!(glimmer(1 << 20).max_len, 1_048_320);
    assert!(glimmer(1 << 20).check().is_ok());
    assert_eq!(glimmer(262_144).max_len, 263_040);
    assert!(glimmer((1 << 20) + 1).check().is_err());
    let slots = |config: EngineConfig, slots| EngineConfig { slots, ..config };
    assert!(slots(qwen4(9216), 2).check().is_ok());
    assert!(slots(qwen4(9216), 0).check().is_err());
    let small = config(Model::Smollm2_1_7bInstruct, 5000, None);
    assert!(slots(small.clone(), 2).check().is_err());
    assert_eq!(small.max_len, 5000);
    assert!(small.check().is_ok());
    assert!(config(Model::Smollm2_1_7bInstruct, 16_384, None)
        .check()
        .is_err());
    for model in Model::ALL {
        assert!(model.default_max_len() <= model.trained_len());
    }
}

#[test]
fn each_model_is_served_in_its_own_layouts_and_the_rest_are_refused_by_name() {
    let config = |model: Model, layout: &str| {
        let layout = LayoutSpec::parse(layout).unwrap();
        EngineConfig {
            model,
            chunks: model.default_chunks(&layout, model.default_max_len()),
            layout,
            max_len: model.default_max_len(),
            experts: Format::Bfp4,
            quantized: None,
            slots: model.default_slots(),
            policy: Policy::default(),
            keep: None,
            keep_host: None,
            guess: model.blocks().first().copied(),
        }
    };
    let said = |model, layout| config(model, layout).check().err();
    for model in Model::ALL {
        assert_eq!(said(model, model.layouts().default), None);
        let (staged, one) = (
            model == Model::Qwen4_35bA3b,
            !matches!(model, Model::Qwen4_35bA3b | Model::MuseGlimmer1_5),
        );
        for (layout, served) in [
            ("0", one),
            ("1", one),
            ("tp:0,1", !staged),
            ("tp:1,0", !staged),
            ("pipeline:0,1", staged),
            ("pp:1,0", staged),
            ("pipeline:0,1,2", staged),
            ("pipeline:0,1,2,3", staged),
            ("tp:0,1,2,3", false),
            ("cards=0,1,2,3;tp=2;pp=2", false),
        ] {
            let said = said(model, layout);
            assert_eq!(said.is_none(), served, "{model:?} {layout}: {said:?}");
            if let Some(said) = said {
                assert!(said.contains(model.name()) && said.contains(model.layouts().default));
            }
        }
        let twice = said(model, "cards=0,1;replicas=2").unwrap();
        assert!(twice.contains("start one for each"), "{twice}");
    }
    for (model, a_card) in [
        (Model::Qwen4_35bA3b, "37.0"),
        (Model::MuseGlimmer1_5, "30.9"),
    ] {
        let said = said(model, "0").unwrap();
        assert!(said.contains(a_card) && said.contains("34.2 GB"), "{said}");
    }
}

#[test]
fn a_layout_is_run_on_the_cards_it_names_in_their_order() {
    let run = |model: Model, layout: &str| model.run(&LayoutSpec::parse(layout).unwrap());
    let on = |cards: &[u16]| cards.iter().copied().map(TtDevice::new).collect();
    let (small, qwen4) = (Model::Smollm2_1_7bInstruct, Model::Qwen4_35bA3b);
    assert_eq!(run(small, "1"), Run::Device(Topology::single(1)));
    assert_eq!(
        run(small, "tp:1,0"),
        Run::Device(Topology::TensorParallel { cards: [1, 0] })
    );
    assert_eq!(run(qwen4, "pp:1,0"), Run::Stages(on(&[1, 0])));
    assert_eq!(run(qwen4, "pp:2,1,0"), Run::Stages(on(&[2, 1, 0])));
    assert_eq!(
        run(Model::MuseGlimmer1_5, "tp:1,0"),
        Run::Shards(on(&[1, 0]))
    );
    // Two cards: as the stages were cut before there could be more.
    let layers = QWEN4_35B_A3B.mixer.layers;
    let halves = partition_layers(&vec![1.0; layers], [0.0; 2], 2);
    assert_eq!(halves, [0..layers / 2, layers / 2..layers]);
}
