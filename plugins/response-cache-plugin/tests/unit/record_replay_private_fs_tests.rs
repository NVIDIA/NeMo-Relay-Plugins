// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(super) fn assert_private(path: &Path, directory: bool) {
    #[cfg(target_os = "macos")]
    {
        let listing = std::process::Command::new("/bin/ls")
            .arg("-lde")
            .arg(path)
            .output()
            .unwrap();
        assert!(listing.status.success());
        let listing = String::from_utf8(listing.stdout).unwrap();
        assert!(
            !listing.split_whitespace().next().unwrap().contains('+'),
            "{listing}"
        );
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(path).unwrap().permissions().mode() & 0o777,
            if directory { 0o700 } else { 0o600 },
            "{}",
            path.display()
        );
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::{
            Foundation::LocalFree,
            Security::{Authorization::*, *},
        };
        let file = if directory {
            windows::handle(path, false, false, true).unwrap()
        } else {
            File::open(path).unwrap()
        };
        let mut descriptor = std::ptr::null_mut();
        let status = unsafe {
            GetSecurityInfo(
                file.as_raw_handle(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut descriptor,
            )
        };
        assert_eq!(status, 0);
        let mut string = std::ptr::null_mut();
        assert_ne!(
            unsafe {
                ConvertSecurityDescriptorToStringSecurityDescriptorW(
                    descriptor,
                    SDDL_REVISION_1,
                    DACL_SECURITY_INFORMATION,
                    &mut string,
                    std::ptr::null_mut(),
                )
            },
            0
        );
        let mut len = 0;
        while unsafe { *string.add(len) } != 0 {
            len += 1;
        }
        let sddl = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(string, len) });
        unsafe {
            LocalFree(string.cast());
            LocalFree(descriptor);
        }
        assert!(
            sddl.starts_with("D:P"),
            "inherited access is not blocked: {sddl}"
        );
        let (_, ace) = sddl.split_once('(').unwrap();
        assert!(matches!(ace, "A;OICI;FA;;;OW)" | "A;;FA;;;OW)"), "{sddl}");
    }
}

#[test]
fn private_storage_including_rewrites_and_existing_files() {
    let root = tempfile::tempdir().unwrap();
    let out = root.path().join("new-parent/output");
    directory(&out).unwrap();
    assert_private(&out, true);
    assert_private(out.parent().unwrap(), true);
    let path = out.join("output.jsonl");
    for _ in 0..2 {
        let mut file = open(&path, true, false).unwrap();
        use std::io::Write;
        file.write_all(b"secret\n").unwrap();
        assert_private(&path, false);
    }
    assert_eq!(fs::read_to_string(&path).unwrap(), "secret\nsecret\n");
    let status = out.join("status.json");
    for value in [1, 2] {
        super::super::trace::atomic_json(&status, &serde_json::json!({"v":value})).unwrap();
        assert_private(&status, false);
    }
    assert!(fs::read_to_string(status).unwrap().contains('2'));
}

#[cfg(unix)]
#[test]
fn repairs_existing_modes_without_changing_parent() {
    use std::os::unix::fs::PermissionsExt;
    let root = tempfile::tempdir().unwrap();
    fs::set_permissions(root.path(), fs::Permissions::from_mode(0o755)).unwrap();
    let out = root.path().join("output");
    fs::create_dir(&out).unwrap();
    fs::set_permissions(&out, fs::Permissions::from_mode(0o755)).unwrap();
    directory(&out).unwrap();
    assert_private(&out, true);
    assert_eq!(
        fs::metadata(root.path()).unwrap().permissions().mode() & 0o777,
        0o755
    );
    let path = out.join("existing.jsonl");
    fs::write(&path, "old\n").unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
    drop(open(&path, true, false).unwrap());
    assert_private(&path, false);
}

#[cfg(unix)]
#[test]
fn rejects_symbolic_links() {
    use std::os::unix::fs::symlink;
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("target");
    fs::write(&target, "untouched").unwrap();
    let link = root.path().join("link");
    symlink(&target, &link).unwrap();
    assert!(open(&link, true, false).is_err());
    let status = root.path().join("status.json");
    symlink(&target, status.with_extension("json.tmp")).unwrap();
    super::super::trace::atomic_json(&status, &serde_json::json!({})).unwrap();
    assert!(
        fs::symlink_metadata(status.with_extension("json.tmp"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
    let hard_link = root.path().join("hard-link");
    fs::hard_link(&target, &hard_link).unwrap();
    assert!(open(&hard_link, true, false).is_err());
    let dir_link = root.path().join("dir-link");
    symlink(root.path(), &dir_link).unwrap();
    assert!(directory(&dir_link).is_err());
    assert_eq!(fs::read_to_string(target).unwrap(), "untouched");
}

#[test]
fn every_trace_file_is_private_before_and_after_writing() {
    let root = tempfile::tempdir().unwrap();
    let trace = root.path().join("trace");
    fs::create_dir(&trace).unwrap();
    let mut writer =
        super::super::trace::Writer::create(&trace, &serde_json::json!({}), "nonce", "activation")
            .unwrap();
    assert_private(&trace, true);
    for entry in fs::read_dir(&trace).unwrap() {
        assert_private(&entry.unwrap().path(), false);
    }
    for kind in ["calls", "requests", "tools"] {
        writer
            .append(
                kind,
                &serde_json::json!({"prompt":"sk-FAKE-SECRET-1234567890"}),
            )
            .unwrap();
    }
    writer.sync().unwrap();
    for entry in fs::read_dir(&trace).unwrap() {
        assert_private(&entry.unwrap().path(), false);
    }
}

#[test]
fn invalid_storage_fails_before_creating_trace_files() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("not-a-directory");
    fs::write(&path, "untouched").unwrap();
    let result =
        super::super::trace::Writer::create(&path, &serde_json::json!({}), "nonce", "activation");
    assert!(matches!(result, Err("trace_unwritable")));
    assert_eq!(fs::read_to_string(path).unwrap(), "untouched");
}

#[cfg(target_os = "macos")]
#[test]
fn removes_macos_acl_grants_as_well_as_mode_bits() {
    fn grant_read(path: &Path) {
        let rule = if path.is_dir() {
            "everyone allow read,readattr,readextattr,readsecurity,file_inherit,directory_inherit"
        } else {
            "everyone allow read,readattr,readextattr,readsecurity"
        };
        assert!(
            std::process::Command::new("/bin/chmod")
                .args(["+a", rule])
                .arg(path)
                .status()
                .unwrap()
                .success()
        );
    }
    let root = tempfile::tempdir().unwrap();
    grant_read(root.path());
    let output = root.path().join("output");
    fs::create_dir(&output).unwrap();
    directory(&output).unwrap();
    assert_private(&output, true);
    let path = output.join("existing.jsonl");
    fs::write(&path, "old\n").unwrap();
    grant_read(&path);
    drop(open(&path, true, false).unwrap());
    assert_private(&path, false);
}

#[test]
fn interrupted_atomic_write_does_not_block_output_directory_reuse() {
    use std::io::Write;

    let root = tempfile::tempdir().unwrap();
    directory(root.path()).unwrap();
    let path = root.path().join("armed.json");
    let legacy_temp = root.path().join("armed.json.tmp");
    fs::write(&legacy_temp, b"legacy interrupted write").unwrap();

    let interrupted_temp = root
        .path()
        .join(format!("armed.json.{}.tmp", uuid::Uuid::new_v4()));
    let mut file = open(&interrupted_temp, false, true).unwrap();
    file.write_all(b"{\"incomplete\":").unwrap();
    drop(file);
    assert_private(&interrupted_temp, false);

    for run in [1, 2] {
        let value = serde_json::json!({"run": run});
        super::super::trace::atomic_json(&path, &value).unwrap();
        let stored: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(stored, value);
        assert_private(&path, false);
    }
    assert_eq!(fs::read(&legacy_temp).unwrap(), b"legacy interrupted write");
    assert_eq!(fs::read(&interrupted_temp).unwrap(), b"{\"incomplete\":");
    assert_eq!(fs::read_dir(root.path()).unwrap().count(), 3);
}

#[test]
fn failed_atomic_rename_cleans_up_private_temporary_file() {
    let root = tempfile::tempdir().unwrap();
    directory(root.path()).unwrap();
    let path = root.path().join("armed.json");
    fs::create_dir(&path).unwrap();
    assert!(super::super::trace::atomic_json(&path, &serde_json::json!({"run": 1})).is_err());
    assert!(path.is_dir());
    assert_eq!(fs::read_dir(root.path()).unwrap().count(), 1);

    fs::remove_dir(&path).unwrap();
    super::super::trace::atomic_json(&path, &serde_json::json!({"run": 2})).unwrap();
    assert_private(&path, false);
    assert_eq!(fs::read_dir(root.path()).unwrap().count(), 1);
}
