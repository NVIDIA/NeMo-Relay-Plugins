// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private storage for traces and diagnostic output. Never change a parent
//! supplied by the operator; newly created parent directories are private.

use std::fs::{self, File};
use std::io;
use std::path::Path;

pub fn directory(path: &Path) -> io::Result<()> {
    if !path.exists() {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            if !parent.exists() {
                directory(parent)?;
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            match fs::DirBuilder::new().mode(0o700).create(path) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            }
        }
        #[cfg(windows)]
        windows::create_directory(path)?;
    }
    if fs::symlink_metadata(path)?.file_type().is_symlink() || !path.is_dir() {
        return Err(io::Error::other(
            "trace storage must be a directory, not a link",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
        let handle = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_DIRECTORY)
            .open(path)?;
        let metadata = handle.metadata()?;
        // Do not change another user's directory, even when running as root.
        if metadata.uid() != unsafe { libc::geteuid() } {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "trace directory has another owner",
            ));
        }
        #[cfg(target_os = "macos")]
        macos::clear_acl(&handle)?;
        handle.set_permissions(fs::Permissions::from_mode(0o700))?;
    }
    #[cfg(windows)]
    windows::restrict_directory(path)?;
    Ok(())
}

pub fn open(path: &Path, append: bool, create_new: bool) -> io::Result<File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
        let file = fs::OpenOptions::new()
            .write(true)
            .append(append)
            .create(!create_new)
            .create_new(create_new)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path)?;
        let metadata = file.metadata()?;
        if metadata.uid() != unsafe { libc::geteuid() } || metadata.nlink() != 1 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "trace file must have one link and belong to the current user",
            ));
        }
        if !metadata.is_file() {
            return Err(io::Error::other("trace storage must be a regular file"));
        }
        #[cfg(target_os = "macos")]
        macos::clear_acl(&file)?;
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
        Ok(file)
    }
    #[cfg(windows)]
    windows::open(path, append, create_new)
}

// macOS ACL grants are independent of chmod's permission bits. Remove them
// before writing data, including grants inherited from shared directories.
#[cfg(target_os = "macos")]
mod macos {
    use super::*;
    use std::ffi::c_void;
    use std::os::fd::AsRawFd;

    unsafe extern "C" {
        fn acl_init(count: i32) -> *mut c_void;
        fn acl_set_fd(fd: i32, acl: *mut c_void) -> i32;
        fn acl_free(acl: *mut c_void) -> i32;
    }

    pub fn clear_acl(file: &File) -> io::Result<()> {
        // acl_init allocates an empty ACL. acl_set_fd copies it, and acl_free
        // releases it on both success and failure. The file owns the live fd.
        let acl = unsafe { acl_init(0) };
        if acl.is_null() {
            return Err(io::Error::last_os_error());
        }
        let result = if unsafe { acl_set_fd(file.as_raw_fd(), acl) } == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        };
        unsafe {
            acl_free(acl);
        }
        result
    }
}

#[cfg(windows)]
mod windows {
    use super::*;
    use std::os::windows::{
        ffi::OsStrExt,
        io::{AsRawHandle, FromRawHandle},
    };
    use std::ptr::{null, null_mut};
    use windows_sys::Win32::{
        Foundation::{GENERIC_WRITE, INVALID_HANDLE_VALUE, LocalFree},
        Security::{Authorization::*, *},
        Storage::FileSystem::*,
    };

    // OW is the Windows Owner Rights SID. The protected DACL disables inherited
    // grants, including grants to Users or Everyone on a shared parent folder.
    struct Descriptor(PSECURITY_DESCRIPTOR);
    impl Descriptor {
        fn new() -> io::Result<Self> {
            let sddl: Vec<u16> = "D:P(A;OICI;FA;;;OW)\0".encode_utf16().collect();
            let mut descriptor = null_mut();
            if unsafe {
                ConvertStringSecurityDescriptorToSecurityDescriptorW(
                    sddl.as_ptr(),
                    SDDL_REVISION_1,
                    &mut descriptor,
                    null_mut(),
                )
            } == 0
            {
                return Err(io::Error::last_os_error());
            }
            Ok(Self(descriptor))
        }
        fn attributes(&self) -> SECURITY_ATTRIBUTES {
            SECURITY_ATTRIBUTES {
                nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
                lpSecurityDescriptor: self.0,
                bInheritHandle: 0,
            }
        }
        fn restrict(&self, file: &File) -> io::Result<()> {
            let mut present = 0;
            let mut defaulted = 0;
            let mut acl = null_mut();
            if unsafe { GetSecurityDescriptorDacl(self.0, &mut present, &mut acl, &mut defaulted) }
                == 0
            {
                return Err(io::Error::last_os_error());
            }
            let status = unsafe {
                SetSecurityInfo(
                    file.as_raw_handle(),
                    SE_FILE_OBJECT,
                    DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                    null_mut(),
                    null_mut(),
                    acl,
                    null(),
                )
            };
            if status != 0 {
                return Err(io::Error::from_raw_os_error(status as i32));
            }
            Ok(())
        }
    }
    impl Drop for Descriptor {
        fn drop(&mut self) {
            unsafe {
                LocalFree(self.0);
            }
        }
    }
    fn wide(path: &Path) -> io::Result<Vec<u16>> {
        let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
        if wide.contains(&0) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "path contains a null character",
            ));
        }
        wide.push(0);
        Ok(wide)
    }
    pub fn create_directory(path: &Path) -> io::Result<()> {
        let descriptor = Descriptor::new()?;
        let path = wide(path)?;
        if unsafe { CreateDirectoryW(path.as_ptr(), &descriptor.attributes()) } == 0 {
            let error = io::Error::last_os_error();
            if error.kind() != io::ErrorKind::AlreadyExists {
                return Err(error);
            }
        }
        Ok(())
    }
    pub fn restrict_directory(path: &Path) -> io::Result<()> {
        let file = handle(path, false, false, true)?;
        Descriptor::new()?.restrict(&file)
    }
    pub(super) fn handle(
        path: &Path,
        append: bool,
        create_new: bool,
        directory: bool,
    ) -> io::Result<File> {
        let descriptor = Descriptor::new()?;
        let access = if directory {
            READ_CONTROL | WRITE_DAC | FILE_READ_ATTRIBUTES
        } else if append {
            (FILE_GENERIC_WRITE & !FILE_WRITE_DATA) | WRITE_DAC
        } else {
            GENERIC_WRITE | WRITE_DAC
        };
        let path = wide(path)?;
        let raw = unsafe {
            CreateFileW(
                path.as_ptr(),
                access,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                &descriptor.attributes(),
                if directory {
                    OPEN_EXISTING
                } else if create_new {
                    CREATE_NEW
                } else {
                    OPEN_ALWAYS
                },
                FILE_FLAG_OPEN_REPARSE_POINT
                    | if directory {
                        FILE_FLAG_BACKUP_SEMANTICS
                    } else {
                        FILE_ATTRIBUTE_NORMAL
                    },
                null_mut(),
            )
        };
        if raw == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }
        let file = unsafe { File::from_raw_handle(raw) };
        use std::os::windows::fs::MetadataExt;
        if file.metadata()?.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(io::Error::other(
                "trace storage must not be a reparse point",
            ));
        }
        Ok(file)
    }
    pub fn open(path: &Path, append: bool, create_new: bool) -> io::Result<File> {
        let file = handle(path, append, create_new, false)?;
        Descriptor::new()?.restrict(&file)?;
        Ok(file)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/record_replay_private_fs_tests.rs"]
mod tests;
