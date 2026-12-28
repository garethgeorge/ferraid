//! Unified Bolero fuzz targets (11 host + 3 Linux datapath).
//!
//! Under `cargo test`, Bolero replays every curated seed under
//! `tests/__fuzz__/<target>/corpus/` (plus any saved crashes) and executes a
//! bounded PRNG sweep (`with_iterations`).
//!
//! Under `./scripts/bolero.sh run <target>` (via `just fuzz-target <target>` or
//! `just fuzz-asan <target>`), Bolero ignores `with_iterations` and drives the
//! target with libFuzzer (pure stable Rust by default, or ASan via `--asan`
//! using `RUSTC_BOOTSTRAP=1` + `-Zsanitizer=address`).

mod datapath;

// --- Fast parser / codec targets ---

#[test]
fn fuzz_sealed_page() {
    bolero::check!(name = "fuzz_sealed_page")
        .with_iterations(128)
        .for_each(ferraid_sim::parser_fuzz::fuzz_sealed_page_bytes);
}

#[test]
fn fuzz_config_page() {
    bolero::check!(name = "fuzz_config_page")
        .with_iterations(128)
        .for_each(ferraid_sim::parser_fuzz::fuzz_config_page_bytes);
}

#[test]
fn fuzz_task_checkpoints() {
    bolero::check!(name = "fuzz_task_checkpoints")
        .with_iterations(128)
        .for_each(ferraid_sim::parser_fuzz::fuzz_task_checkpoints_bytes);
}

#[test]
fn fuzz_intent_log() {
    bolero::check!(name = "fuzz_intent_log")
        .with_iterations(128)
        .for_each(ferraid_sim::parser_fuzz::fuzz_intent_log_bytes);
}

#[test]
fn fuzz_array_meta() {
    bolero::check!(name = "fuzz_array_meta")
        .with_iterations(128)
        .for_each(ferraid_sim::parser_fuzz::fuzz_array_meta_bytes);
}

#[test]
fn fuzz_rpc_json() {
    bolero::check!(name = "fuzz_rpc_json")
        .with_iterations(128)
        .for_each(ferraid_sim::parser_fuzz::fuzz_rpc_json_bytes);
}

#[test]
fn fuzz_config_slots() {
    bolero::check!(name = "fuzz_config_slots")
        .with_iterations(128)
        .for_each(ferraid_sim::parser_fuzz::fuzz_config_slots_bytes);
}

// --- Heavier parity / simulation targets ---

#[test]
fn fuzz_parity() {
    bolero::check!(name = "fuzz_parity")
        .with_iterations(32)
        .for_each(ferraid_sim::parity_fuzz::fuzz_parity_bytes);
}

#[test]
fn fuzz_config_2pc() {
    bolero::check!(name = "fuzz_config_2pc")
        .with_iterations(16)
        .for_each(ferraid_sim::sim_fuzz::fuzz_config_2pc_bytes);
}

#[test]
fn fuzz_sync_reentrant() {
    bolero::check!(name = "fuzz_sync_reentrant")
        .with_iterations(16)
        .for_each(ferraid_sim::sim_fuzz::fuzz_sync_reentrant_bytes);
}

#[test]
fn fuzz_array_core() {
    bolero::check!(name = "fuzz_array_core")
        .with_iterations(16)
        .for_each(ferraid_sim::sim_fuzz::fuzz_array_core_bytes);
}

// --- Linux datapath targets ---

#[test]
fn fuzz_gpt() {
    bolero::check!(name = "fuzz_gpt")
        .with_iterations(128)
        .for_each(datapath::gpt::fuzz_gpt_bytes);
}

#[test]
fn fuzz_mountinfo() {
    bolero::check!(name = "fuzz_mountinfo")
        .with_iterations(128)
        .for_each(datapath::mountinfo::fuzz_mountinfo_bytes);
}

#[test]
fn fuzz_assemble() {
    let scratch = datapath::assemble::AssembleScratch::new();
    bolero::check!(name = "fuzz_assemble")
        .with_iterations(8)
        .for_each(|data| datapath::assemble::fuzz_assemble_bytes(&scratch, data));
}

// --- Unified checked-in seed, dict, and crash replay guard ---

#[test]
fn all_bolero_seeds_present_and_replay() {
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::{Path, PathBuf};

    use arbitrary::Unstructured;
    use ferraid_core::parity::ParityKind;
    use ferraid_sim::parity_fuzz::{ParityFuzzSpec, fuzz_parity_bytes};
    use ferraid_sim::parser_fuzz::{
        assert_valid_structured_config_page_seed, emit_host_seeds, fuzz_array_meta_bytes,
        fuzz_config_page_bytes, fuzz_config_slots_bytes, fuzz_intent_log_bytes,
        fuzz_rpc_json_bytes, fuzz_sealed_page_bytes, fuzz_task_checkpoints_bytes,
    };
    use ferraid_sim::sim_fuzz::{
        fuzz_array_core_bytes, fuzz_config_2pc_bytes, fuzz_sync_reentrant_bytes,
    };

    fn read_dir_files(dir: &Path) -> BTreeMap<String, Vec<u8>> {
        let mut map = BTreeMap::new();
        for entry in
            fs::read_dir(dir).unwrap_or_else(|e| panic!("read_dir {} failed: {e}", dir.display()))
        {
            let entry = entry.expect("dir entry");
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let bytes = fs::read(&path)
                .unwrap_or_else(|e| panic!("read seed file {} failed: {e}", path.display()));
            map.insert(name, bytes);
        }
        map
    }

    fn replay_crashes(target_dir: &Path, mut runner: impl FnMut(&[u8])) {
        let crashes_dir = target_dir.join("crashes");
        if !crashes_dir.is_dir() {
            return;
        }
        for (_name, bytes) in read_dir_files(&crashes_dir) {
            runner(&bytes);
        }
    }

    fn assert_dict_non_empty(fuzz_root: &Path, target: &str) {
        let dict = fuzz_root.join(target).join("dict");
        let content = fs::read_to_string(&dict)
            .unwrap_or_else(|e| panic!("expected dict {} failed to read: {e}", dict.display()));
        assert!(
            !content.trim().is_empty(),
            "expected non-empty dict at {}",
            dict.display()
        );
    }

    let tmp = tempfile::Builder::new()
        .prefix("ferraid-host-seeds-")
        .tempdir()
        .expect("create tempdir for emitted host seeds");
    let emitted_count = emit_host_seeds(tmp.path()).expect("emit_host_seeds succeeds");
    let fuzz_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/__fuzz__");

    // (target_name, expects_dict, runner)
    type HostTargetEntry = (&'static str, bool, fn(&[u8]));
    let host_targets: &[HostTargetEntry] = &[
        ("fuzz_sealed_page", true, fuzz_sealed_page_bytes),
        ("fuzz_config_page", true, fuzz_config_page_bytes),
        ("fuzz_task_checkpoints", false, fuzz_task_checkpoints_bytes),
        ("fuzz_intent_log", true, fuzz_intent_log_bytes),
        ("fuzz_array_meta", true, fuzz_array_meta_bytes),
        ("fuzz_rpc_json", true, fuzz_rpc_json_bytes),
        ("fuzz_config_slots", false, fuzz_config_slots_bytes),
        ("fuzz_parity", false, fuzz_parity_bytes),
        ("fuzz_config_2pc", false, fuzz_config_2pc_bytes),
        ("fuzz_sync_reentrant", false, fuzz_sync_reentrant_bytes),
        ("fuzz_array_core", false, fuzz_array_core_bytes),
    ];

    let mut target_count = 0usize;
    let mut emitted_matched = 0usize;

    for &(target, expects_dict, runner) in host_targets {
        target_count += 1;
        let target_dir = fuzz_root.join(target);
        if expects_dict {
            assert_dict_non_empty(&fuzz_root, target);
        }

        let emitted = read_dir_files(&tmp.path().join(target).join("corpus"));
        let checked_in = read_dir_files(&target_dir.join("corpus"));
        assert!(
            !checked_in.is_empty(),
            "checked-in corpus for {target} must be non-empty"
        );

        // Promoted novel seeds (`reg_*`) are permitted alongside emitted seeds.
        let checked_in_base_keys: Vec<&String> = checked_in
            .keys()
            .filter(|name| !name.starts_with("reg_"))
            .collect();
        let emitted_keys: Vec<&String> = emitted.keys().collect();
        assert_eq!(
            checked_in_base_keys, emitted_keys,
            "seed file list mismatch for {target}; regenerate with \
             `cargo run -p ferraid-sim --bin ferraid-sim -- --emit-seeds crates/ferraid-fuzz/tests/__fuzz__`"
        );

        for (name, want) in &emitted {
            let got = &checked_in[name];
            assert_eq!(
                got, want,
                "seed bytes mismatch for {target}/{name}; regenerate with \
                 `cargo run -p ferraid-sim --bin ferraid-sim -- --emit-seeds crates/ferraid-fuzz/tests/__fuzz__`"
            );
            emitted_matched += 1;

            if target == "fuzz_parity" {
                let mut u = Unstructured::new(got);
                let spec = ParityFuzzSpec::from_unstructured(&mut u)
                    .expect("parity seed parses at byte 0");
                match name.as_str() {
                    "seed_zero_len" => {
                        assert_eq!(spec.shard_len, 0);
                        assert_eq!(spec.parity_kinds, vec![ParityKind::P]);
                    }
                    "seed_pqr_dense" => {
                        let slots: Vec<u8> =
                            spec.data_shards.iter().map(|d| d.slot.get()).collect();
                        assert_eq!(slots, vec![0, 1, 2]);
                        assert_eq!(
                            spec.parity_kinds,
                            vec![ParityKind::P, ParityKind::Q, ParityKind::R]
                        );
                        assert_eq!(spec.shard_len, 512);
                    }
                    "seed_word_boundary" => {
                        let slots: Vec<u8> =
                            spec.data_shards.iter().map(|d| d.slot.get()).collect();
                        assert_eq!(slots, vec![0, 63, 64, 127, 128, 191, 192, 254]);
                        assert_eq!(
                            spec.parity_kinds,
                            vec![ParityKind::P, ParityKind::Q, ParityKind::R]
                        );
                        assert_eq!(spec.shard_len, 64);
                    }
                    "seed_wide_255" => {
                        assert_eq!(spec.data_shards.len(), 255);
                        assert_eq!(
                            spec.parity_kinds,
                            vec![ParityKind::P, ParityKind::Q, ParityKind::R]
                        );
                        assert_eq!(spec.shard_len, 1024);
                    }
                    other => panic!("unexpected fuzz_parity seed {other}"),
                }
            } else if target == "fuzz_config_page" && name == "seed_structured" {
                assert_valid_structured_config_page_seed(got);
            }
        }

        // Replay every corpus file (emitted + promoted `reg_*`) and any saved crashes.
        for bytes in checked_in.values() {
            runner(bytes);
        }
        replay_crashes(&target_dir, runner);
    }
    assert_eq!(emitted_matched, emitted_count);

    // --- Datapath targets (3) ---

    // 1. fuzz_gpt
    target_count += 1;
    assert_dict_non_empty(&fuzz_root, "fuzz_gpt");
    let gpt_dir = fuzz_root.join("fuzz_gpt");
    let gpt_seeds = read_dir_files(&gpt_dir.join("corpus"));
    assert!(!gpt_seeds.is_empty(), "fuzz_gpt corpus must be non-empty");
    let gpt_valid = gpt_seeds
        .get("seed_valid_512.bin")
        .expect("fuzz_gpt/corpus/seed_valid_512.bin must exist");
    let parsed_gpt =
        ferraid_datapath::disk::gpt::read_gpt_from(gpt_valid, gpt_valid.len() as u64, 512)
            .expect("fuzz_gpt/seed_valid_512.bin must parse cleanly")
            .expect("fuzz_gpt/seed_valid_512.bin must contain a valid GPT");
    assert!(
        !parsed_gpt.partitions.is_empty(),
        "fuzz_gpt/seed_valid_512.bin must contain at least one GPT partition"
    );
    for bytes in gpt_seeds.values() {
        datapath::gpt::fuzz_gpt_bytes(bytes);
    }
    replay_crashes(&gpt_dir, datapath::gpt::fuzz_gpt_bytes);

    // 2. fuzz_mountinfo
    target_count += 1;
    assert_dict_non_empty(&fuzz_root, "fuzz_mountinfo");
    let mountinfo_dir = fuzz_root.join("fuzz_mountinfo");
    let mountinfo_seeds = read_dir_files(&mountinfo_dir.join("corpus"));
    assert!(
        !mountinfo_seeds.is_empty(),
        "fuzz_mountinfo corpus must be non-empty"
    );
    let mountinfo_valid = mountinfo_seeds
        .get("seed_valid.txt")
        .expect("fuzz_mountinfo/corpus/seed_valid.txt must exist");
    let mountinfo_text = std::str::from_utf8(mountinfo_valid)
        .expect("fuzz_mountinfo/seed_valid.txt must be valid UTF-8");
    let sda = ferraid_datapath::disk::mountinfo::parse_mountinfo_for_dev(mountinfo_text, 8, 0);
    assert_eq!(sda.len(), 1);
    assert_eq!(sda[0].mountpoint, "/mnt/data pool");
    assert!(!sda[0].read_only);
    assert_eq!(sda[0].fstype, "ext4");
    let nvme = ferraid_datapath::disk::mountinfo::parse_mountinfo_for_dev(mountinfo_text, 259, 0);
    assert_eq!(nvme.len(), 1);
    assert_eq!(nvme[0].mountpoint, "/mnt/nvme");
    assert!(nvme[0].read_only);
    assert_eq!(nvme[0].fstype, "xfs");
    for bytes in mountinfo_seeds.values() {
        datapath::mountinfo::fuzz_mountinfo_bytes(bytes);
    }
    replay_crashes(&mountinfo_dir, datapath::mountinfo::fuzz_mountinfo_bytes);

    // 3. fuzz_assemble
    target_count += 1;
    let assemble_dir = fuzz_root.join("fuzz_assemble");
    let assemble_seeds = read_dir_files(&assemble_dir.join("corpus"));
    assert!(
        !assemble_seeds.is_empty(),
        "fuzz_assemble corpus must be non-empty"
    );
    let scratch = datapath::assemble::AssembleScratch::new();
    let valid_pool_seed = assemble_seeds
        .get("seed_valid_pool")
        .expect("fuzz_assemble/corpus/seed_valid_pool must exist");
    assert!(
        datapath::assemble::fuzz_assemble_bytes_opens_pool(&scratch, valid_pool_seed),
        "fuzz_assemble/seed_valid_pool must open a valid offline pool"
    );
    for (name, bytes) in &assemble_seeds {
        if name == "seed_valid_pool" {
            continue; // already replayed above
        }
        datapath::assemble::fuzz_assemble_bytes(&scratch, bytes);
    }
    replay_crashes(&assemble_dir, |bytes| {
        datapath::assemble::fuzz_assemble_bytes(&scratch, bytes)
    });

    assert_eq!(target_count, 14, "expected exactly 14 Bolero targets");
}
