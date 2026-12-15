// Copyright (c) 2024-2026 Mikko Tanner. All rights reserved.

// nix types are part of the public API (`Entry`, `Type`, `Iter`, `Errno`), so
// re-export the crate: downstream can name them without a version-matched dep
pub use nix;

use bitflags::bitflags;
use custom_xxh3::{hash_bytes, QuickXxh3Hasher, Xxh3Hashable};
use dashmap::{mapref::one::RefMut, DashMap};
use enhvec::{EnhVec, Sorting};
use miniutils::{ToDebug, ToDisplay};
use nix::{
    dir::{Entry, Type},
    errno::Errno,
    fcntl::{fcntl, open, openat2, readlinkat, AtFlags, FcntlArg, OFlag, OpenHow, ResolveFlag},
    sys::stat::{fstat, fstatat, mkdirat, Mode},
    unistd::{lseek, unlinkat, UnlinkatFlags, Whence},
    NixPath,
};
use std::{
    cell::Cell,
    cmp::{Eq, Ord, Ordering, PartialEq, PartialOrd},
    collections::VecDeque,
    ffi::{CStr, OsStr, OsString},
    fmt::{self, Debug, Display, Formatter},
    fs::{read_link, File, OpenOptions},
    hash::{Hash, Hasher},
    io,
    iter::FusedIterator,
    marker::PhantomData,
    mem,
    ops::{Deref, DerefMut},
    os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd, RawFd},
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    rc::Rc,
    sync::{
        atomic::{AtomicI32, Ordering::Relaxed},
        OnceLock,
    },
    vec,
};
use timesince::TimeSinceEpoch;
use tracing::{debug, instrument, trace, warn};

#[cfg(feature = "size_of")]
use size_of::{Context, SizeOf};
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// A `statx` mask for the `stat` fields plus the birth time: what [fstatx] and [statx_at] are usually asked for.
pub const STATX_WITH_BTIME: u32 = libc::STATX_BASIC_STATS | libc::STATX_BTIME;

const DOT1: &[u8] = b".";
const DOT2: &[u8] = b"..";
const LOOKAHEAD_BUFFER_SIZE: usize = 64;
/**
Size of the buffer one `getdents64` call fills: what glibc's `opendir`
takes at the least. It holds about a thousand entries with names of
ordinary length, so all but large directories are read in one call (and
a second one that says there is no more).
*/
const DIR_BUF_SIZE: usize = 32 * 1024;
/// Offset of `d_name` in the kernel's `struct linux_dirent64`: `d_ino` and
/// `d_off` (8 bytes each), `d_reclen` (2) and `d_type` (1) come before it.
const DIRENT_NAME_AT: usize = 19;
const PROC_FD_PATH: &str = "/proc/self/fd";
/*
Flags of the opens relative to a directory fd (`openat_how()` adds
`O_CLOEXEC` to all of them):
- `O_NOFOLLOW`: a symlink in the last component fails instead of being
  followed (`ENOTDIR` for a directory open, `ELOOP` for a file open).
- `O_NONBLOCK`: a FIFO (or an entry swapped for one) cannot block the
  open; it has no effect on reading regular files or directories.
*/
const DIR_OPEN_FLAGS: OFlag = OFlag::O_RDONLY
    .union(OFlag::O_DIRECTORY)
    .union(OFlag::O_NOFOLLOW)
    .union(OFlag::O_NONBLOCK);
const READ_NOFOLLOW_FLAGS: OFlag = OFlag::O_RDONLY
    .union(OFlag::O_NOFOLLOW)
    .union(OFlag::O_NONBLOCK);
/// An `O_PATH` directory fd: a place to resolve from, not a stream to list.
const PATH_FD_FLAGS: OFlag = OFlag::O_PATH.union(OFlag::O_DIRECTORY);
/// Resolution of the no-symlink opens: beneath the dirfd, no symlink in any component.
const RESOLVE_NO_LINKS: ResolveFlag =
    ResolveFlag::RESOLVE_BENEATH.union(ResolveFlag::RESOLVE_NO_SYMLINKS);
/// The longest relative path one `openat2` takes: `PATH_MAX` includes the NUL.
const PATH_CHUNK_MAX: usize = libc::PATH_MAX as usize - 1;
/**
Settling window for the `state_changed_fast()` pre-check. A baseline
whose directory timestamps ([DirStamp]) lie within this window of the
pass start is "racy": a change in the same timestamp granule would not
have moved them, so the pre-check does not trust an unchanged stamp and
runs the full comparison. Covers filesystem timestamp granularity (1 s
on older filesystems, 2 s on FAT), f64 rounding and minor clock skew.
*/
const MTIME_SLACK_SECS: f64 = 2.0;
/**
Filesystems (`statfs.f_type`, the values of `linux/magic.h`) whose
directories do not move their timestamps when their entries change: the
kernel makes the entries up as they are looked up (procfs), or adds and
removes them without touching the parent's times (kernfs: sysfs, the
cgroup filesystems; and the other in-kernel views). A [DirStamp] proves
nothing there, so `state_changed_fast()` always runs the full comparison
on them. Our own constants: libc types its ones differently per target.
*/
const STAMPLESS_FS: [u32; 13] = [
    0x0000_9fa0, // proc
    0x6265_6572, // sysfs
    0x0027_e0eb, // cgroup
    0x6367_7270, // cgroup2
    0x6462_6720, // debugfs
    0x7472_6163, // tracefs
    0x7363_6673, // securityfs
    0x6265_6570, // configfs
    0x0000_1cd1, // devpts
    0x6165_676c, // pstore
    0xf97c_ff8c, // selinuxfs
    0x6e73_6673, // nsfs
    0x4249_4e4d, // binfmt_misc
];
/// How often an `openat2` that answers `EAGAIN` is tried again: see `openat_how()`.
const OPEN_RETRIES: usize = 32;
/*
Stable typenum values for `EntryExt::typenum()`. They feed the
[DirectoryState] digests, so they are pinned to the kernel's `d_type`
ABI (`DT_*`) rather than derived from nix's [Type] discriminants, which
upstream could reorder and thereby silently change every stored hash.
NOTE: v0.4 used the nix enum order (0..6, unknown = 254); v0.5.0 switched
to `DT_*` together with the digest fold, so 0.4 and 0.5 hashes differ.
*/
const TYPENUM_FIFO:    u8 = libc::DT_FIFO;
const TYPENUM_CHR:     u8 = libc::DT_CHR;
const TYPENUM_DIR:     u8 = libc::DT_DIR;
const TYPENUM_BLK:     u8 = libc::DT_BLK;
const TYPENUM_REG:     u8 = libc::DT_REG;
const TYPENUM_LNK:     u8 = libc::DT_LNK;
const TYPENUM_SOCK:    u8 = libc::DT_SOCK;
const TYPENUM_UNKNOWN: u8 = libc::DT_UNKNOWN;
/*
Inline capacity of [EntryName] in bytes, including the trailing NUL. 39
keeps the enum at 48 bytes (payload + tag, 8-aligned because of the heap
variant's `Box`) while fitting names of up to 38 bytes inline - UUIDs
(36) included. Anything longer takes one heap allocation.
*/
const NAME_INLINE_CAP: usize = 39;
bitflags! {
    /**
    Flags of [rename_at] (`renameat2(2)`). Our own rather than nix's: nix
    has `RenameFlags` and `renameat2` only on glibc (it calls the libc
    wrapper), so a musl build would not have the mutator at all - the
    syscall itself is there on both.
    */
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct RenameFlags: libc::c_uint {
        /// Fail with `EEXIST` instead of replacing an existing `new_name`.
        const RENAME_NOREPLACE = libc::RENAME_NOREPLACE;
        /// Swap the two entries atomically; both must exist.
        const RENAME_EXCHANGE = libc::RENAME_EXCHANGE;
        /// Leave a whiteout behind at the source: for overlay / union filesystems only.
        const RENAME_WHITEOUT = libc::RENAME_WHITEOUT;
    }
}

/**
Since we cannot import [std::sys] directly (it's private), we need to
define our own `EntryType`, which is functionally a copy of the original
`std::sys::pal::unix::fs::FileType`.

[EntryType::from_mode] makes one of the mode of a `stat` or a `statx`,
to ask what it is instead of masking with `S_IFMT` by hand.
*/
#[derive(Debug, Clone, Copy, Hash)]
pub struct EntryType(libc::mode_t);

#[rustfmt::skip]
impl EntryType {
    /// The type the `st_mode` of a `stat` names, or the `stx_mode` of a `statx` widened (`.into()`).
    #[inline]
    pub const fn from_mode(mode: libc::mode_t) -> Self { Self(mode) }

    #[inline]
    pub fn is_dir(&self)     -> bool { self.is(libc::S_IFDIR) }
    #[inline]
    pub fn is_file(&self)    -> bool { self.is(libc::S_IFREG) }
    pub fn is_symlink(&self) -> bool { self.is(libc::S_IFLNK) }
    pub fn is_block(&self)   -> bool { self.is(libc::S_IFBLK) }
    pub fn is_char(&self)    -> bool { self.is(libc::S_IFCHR) }
    pub fn is_sock(&self)    -> bool { self.is(libc::S_IFSOCK) }
    pub fn is_fifo(&self)    -> bool { self.is(libc::S_IFIFO) }

    #[inline]
    fn is(&self, mode: libc::mode_t) -> bool { self.masked() == mode }
    #[inline]
    fn masked(&self) -> libc::mode_t { self.0 & libc::S_IFMT }

    /// Return the file type of the entry as a [nix::dir::Type] enum.
    pub fn entry_t(&self) -> Option<Type> {
        match self.masked() {
            libc::S_IFIFO  => Some(Type::Fifo),
            libc::S_IFCHR  => Some(Type::CharacterDevice),
            libc::S_IFDIR  => Some(Type::Directory),
            libc::S_IFBLK  => Some(Type::BlockDevice),
            libc::S_IFREG  => Some(Type::File),
            libc::S_IFLNK  => Some(Type::Symlink),
            libc::S_IFSOCK => Some(Type::Socket),
            /* libc::DT_UNKNOWN | */ _ => None,
        }
    }
}

/**
Sentinel for "uninitialized DirFd." Picked so it cannot collide with any
real fd: the kernel only hands out non-negative values, and `i32::MIN` is
distinct from every stale-fd encoding (see `clear()` below).
*/
const UNINIT_FD: RawFd = i32::MIN;

/**
A thin wrapper around a [[RawFd]] with some extra functionality.

Notably, a [DirFd] can resolve its path from the file descriptor, and a
negative value indicates that the file descriptor used to be open.

Due to internally using an [AtomicI32], it is thread-safe.

Mapping:
- `DirFd >= 0` : Open file descriptor. `fd == 0` is a valid (open) fd -
  it's stdin's slot, but a process that closed stdin can legitimately
  receive it from `open()`.
- `DirFd == i32::MIN` : Uninitialized (the default state).
- `DirFd < 0` (other than `i32::MIN`) : The fd was previously open and has
  been cleared. The original fd is recoverable as `!stored` (bitwise NOT),
  which keeps stale-from-fd-0 distinguishable from uninitialized.
*/
#[derive(Debug)]
pub struct DirFd(AtomicI32);

impl DirFd {
    /**
    Snapshot the raw fd of `fd`, which stays owned by the caller - a
    [DirFd] never closes anything. Takes a reference: by value, an owned
    `File` / `OwnedFd` was dropped (and closed) inside `new()`, leaving a
    `DirFd` that claimed an open fd.
    */
    pub fn new<Fd: AsRawFd>(fd: &Fd) -> Self {
        DirFd(fd.as_raw_fd().into())
    }

    /// Returns the file descriptor.
    #[inline]
    pub fn fd(&self) -> RawFd {
        self.0.load(Relaxed)
    }

    /// Whether the file descriptor is open. fd 0 is a valid (open) fd.
    pub fn is_open(&self) -> bool {
        self.fd() >= 0
    }

    /**
    Set the inner file descriptor.

    - Returns the file descriptor if it was set successfully.
    - If the fd is already set, returns an error with the existing fd.

    In the latter case, the caller should clear the existing fd first.

    Atomic with respect to other `set` / `clear` calls: two concurrent
    `set`s cannot both succeed, and a concurrent `clear` either lands
    before or after - never in between the check and the store.
    */
    // `fetch_update` was renamed `try_update` in Rust 1.95; the MSRV is 1.89
    #[allow(deprecated)]
    pub fn set(&self, fd: RawFd) -> Result<RawFd, RawFd> {
        self.0
            .fetch_update(Relaxed, Relaxed, |current| {
                if current >= 0 { None } else { Some(fd) }
            })
            .map(|_| fd)
    }

    /**
    Clear the file descriptor.

    If the fd is open, we encode it as `!fd` (bitwise NOT) so that even
    `fd == 0` produces a distinct non-zero stale marker (`-1`). If the
    stored value is already stale or uninit, we bury it at [UNINIT_FD].

    Atomic with respect to other `set` / `clear` calls.
    */
    #[allow(deprecated)] // see `set()`
    pub fn clear(&self) {
        let _ = self.0.fetch_update(Relaxed, Relaxed, |current| {
            Some(if current >= 0 { !current } else { UNINIT_FD })
        });
    }

    /**
    This relies on proc filesystem being available due to the use of
    `/proc/self/fd` to resolve the path from the file descriptor.

    We return [[io::Error]] on:
    - no file descriptor
    - stale file descriptor
    - procfs not available
    - file descriptor not found in procfs
    - the directory has been deleted (`NotFound`; see [proc_fd_path])
    */
    pub fn path(&self) -> io::Result<PathBuf> {
        let fd: RawFd = self.fd();
        if fd == UNINIT_FD {
            return Err(io::Error::new(io::ErrorKind::NotFound, "no file descriptor"));
        }
        if fd < 0 {
            return Err(io::Error::new(io::ErrorKind::NotFound, "stale file descriptor"));
        }
        proc_fd_path(fd)
    }

    /**
    A [BorrowedFd] view of the stored fd, for the `*_at` functions and
    anything else that wants an fd type rather than a number.

    `DirFd` is not [AsFd] on purpose: a safe `as_fd()` promises that the
    fd stays open for the whole borrow, and a `DirFd` cannot keep that
    promise. It is a snapshot of a number that it does not own; whoever
    does own the fd may close it at any time, and the kernel then reuses
    the number for the next `open()` anywhere in the process. A borrow
    that outlived the close would operate on a stranger's file.

    # Safety

    The fd must be open at the call and must stay open for as long as the
    returned borrow is alive. Hold the owner (the [DirHandle], or the
    [OpenHandles] checkout) for that long, or know by construction that
    nothing closes it.

    # Panics

    Panics if the `DirFd` is stale or uninitialized (`is_open()` is false):
    `BorrowedFd::borrow_raw` forbids `-1`, and the uninit sentinel is no
    fd at all, so misuse becomes a deterministic panic rather than
    undefined behaviour. Test `is_open()` first when the state is unknown.
    */
    pub unsafe fn borrow_fd(&self) -> BorrowedFd<'_> {
        let fd: RawFd = self.fd();
        assert!(
            fd >= 0,
            "DirFd::borrow_fd called on closed or uninitialized DirFd (raw: {fd})",
        );
        /*
        SAFETY: `fd >= 0` satisfies `borrow_raw`'s own precondition (never
        -1). That the fd is open for the borrow's lifetime is the caller's
        contract, stated above; it is why this function is `unsafe`.
        */
        unsafe { BorrowedFd::borrow_raw(fd) }
    }
}

impl Clone for DirFd {
    fn clone(&self) -> Self {
        DirFd(self.fd().into())
    }
}

impl Default for DirFd {
    fn default() -> Self {
        DirFd(UNINIT_FD.into())
    }
}

impl PartialOrd for DirFd {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DirFd {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.fd().cmp(&other.fd())
    }
}

impl PartialEq for DirFd {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.fd() == other.fd()
    }
}

impl Eq for DirFd {}

impl Hash for DirFd {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.fd().hash(state);
    }
}

impl AsRawFd for DirFd {
    fn as_raw_fd(&self) -> RawFd {
        self.fd()
    }
}

impl From<RawFd> for DirFd {
    fn from(fd: RawFd) -> Self {
        DirFd(fd.into())
    }
}

impl From<&DirFd> for RawFd {
    fn from(dirfd: &DirFd) -> Self {
        dirfd.fd()
    }
}

/* ######################################################################### */

/**
Owned, NUL-terminated entry name. Short names (the overwhelming majority)
live inline, longer ones on the heap; either way both the `&CStr` and the
`&[u8]` views are free - no `strlen` per call, unlike `dirent.d_name`.
*/
#[derive(Clone)]
enum EntryName {
    Inline { len: u8, buf: [u8; NAME_INLINE_CAP] },
    Heap(Box<[u8]>),
}

impl EntryName {
    fn new(name: &CStr) -> Self {
        Self::from_with_nul(name.to_bytes_with_nul())
    }

    /// A name from its bytes, which must end with their only NUL: those of
    /// a `CStr`, or of a `getdents64` record up to its first NUL.
    #[inline]
    fn from_with_nul(with_nul: &[u8]) -> Self {
        debug_assert_eq!(with_nul.iter().position(|b: &u8| *b == 0), Some(with_nul.len() - 1));
        if with_nul.len() <= NAME_INLINE_CAP {
            let mut buf: [u8; NAME_INLINE_CAP] = [0; NAME_INLINE_CAP];
            buf[..with_nul.len()].copy_from_slice(with_nul);
            // `len` is the name length without the NUL (fits: cap - 1 < 256)
            Self::Inline { len: (with_nul.len() - 1) as u8, buf }
        } else {
            Self::Heap(with_nul.into())
        }
    }

    /// The name bytes including the trailing NUL.
    #[inline]
    fn with_nul(&self) -> &[u8] {
        match self {
            Self::Inline { len, buf } => &buf[..=*len as usize],
            Self::Heap(bytes) => bytes,
        }
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        let bytes: &[u8] = self.with_nul();
        &bytes[..bytes.len() - 1]
    }

    #[inline]
    fn as_cstr(&self) -> &CStr {
        /*
        SAFETY: `with_nul()` returns exactly the bytes this name was built
        from: those of a `CStr` (`new()` copies `to_bytes_with_nul()`) or
        of a directory record up to and including its first NUL
        (`DirReader::settle()`), so the slice has no interior NUL and
        ends with one.
        */
        unsafe { CStr::from_bytes_with_nul_unchecked(self.with_nul()) }
    }
}

/**
The accessors an entry has with or without its directory fd, written
once for [EntryExt] and [EntryOwned]: both keep the same `name`, `ino`,
`d_type` and `stat` fields and differ only in `stat_ref()` - filled by
`fstatat` on first use on the borrowed entry, answered from the cache
alone on the detached one - which everything stat-derived here goes
through.
*/
macro_rules! entry_accessors {
    () => {
        /// The entry name exactly as `readdir` returned it (no allocation).
        #[inline]
        pub fn file_name(&self) -> &CStr {
            self.name.as_cstr()
        }

        /// Inode number of the entry.
        #[inline]
        pub fn ino(&self) -> u64 {
            self.ino
        }

        /**
        File type as reported by `readdir` (`dirent.d_type`), **without**
        the stat fallback that `file_type()` applies. `None` means the
        filesystem reported `DT_UNKNOWN`.
        */
        #[inline]
        pub fn d_type(&self) -> Option<Type> {
            self.d_type
        }

        /// The [libc::stat] of the entry, a copy of the cached one: see
        /// `stat_ref()`. `None` if the entry cannot be stat()ed.
        pub fn stat(&self) -> Option<libc::stat> {
            self.stat_ref().copied()
        }

        /// Whether the entry has been statted (successfully or not).
        pub fn is_statted(&self) -> bool {
            self.stat.get().is_some()
        }

        /**
        Return the size of the file, in bytes.

        Note that the size is returned as a `u64` to match the
        [std::fs::Metadata] API, even though the underlying [libc::stat]
        struct uses `i64` for the size. Also, if for some reason we cannot
        stat() the file, we return `0`.
        */
        pub fn len(&self) -> u64 {
            match self.stat_ref() {
                Some(stat) => stat.st_size as u64,
                None => 0,
            }
        }

        /// Return the mode of the file as a [libc::mode_t] value (`u32`).
        pub fn mode(&self) -> Option<libc::mode_t> {
            self.stat_ref().map(|s: &libc::stat| s.st_mode)
        }

        /**
        Device (`st_dev`) of the filesystem the entry is on, if it can be
        stat()ed. With `ino()` the entry's identity across directories: two
        entries with the same `(dev, ino)` are the same inode (hard links),
        and a `dev` other than the directory's own marks a mount point.
        */
        pub fn dev(&self) -> Option<libc::dev_t> {
            self.stat_ref().map(|s: &libc::stat| s.st_dev)
        }

        /// Whether the entry is a zero-length file (or stat() failed; see `len()`).
        #[inline]
        pub fn is_empty(&self) -> bool {
            self.len() == 0
        }

        /// Owner uid of the entry, if it can be stat()ed.
        pub fn uid(&self) -> Option<libc::uid_t> {
            self.stat_ref().map(|s: &libc::stat| s.st_uid)
        }

        /// Owner gid of the entry, if it can be stat()ed.
        pub fn gid(&self) -> Option<libc::gid_t> {
            self.stat_ref().map(|s: &libc::stat| s.st_gid)
        }

        /// Number of hard links to the entry, if it can be stat()ed.
        // `nlink_t` is u64 on x86_64 but u32 on e.g. aarch64; `From` covers both,
        // and on the former clippy sees an identity conversion - by design.
        #[allow(clippy::useless_conversion)]
        pub fn nlink(&self) -> Option<u64> {
            self.stat_ref().map(|s: &libc::stat| u64::from(s.st_nlink))
        }

        /**
        Last modification time of the entry, if it can be stat()ed.

        NOTE: [TimeSinceEpoch] is `f64` seconds - roughly microsecond
        precision in the current era. Use `stat()` directly if you need the
        exact nanosecond timespec.
        */
        pub fn mtime(&self) -> Option<TimeSinceEpoch> {
            self.stat_ref().map(|s: &libc::stat| stat_time(s.st_mtime, s.st_mtime_nsec))
        }

        /// Last access time of the entry, if it can be stat()ed. See `mtime()`
        /// for the precision caveat.
        pub fn atime(&self) -> Option<TimeSinceEpoch> {
            self.stat_ref().map(|s: &libc::stat| stat_time(s.st_atime, s.st_atime_nsec))
        }

        /// Last status (inode) change time of the entry, if it can be stat()ed.
        /// See `mtime()` for the precision caveat.
        pub fn ctime(&self) -> Option<TimeSinceEpoch> {
            self.stat_ref().map(|s: &libc::stat| stat_time(s.st_ctime, s.st_ctime_nsec))
        }

        /// The entry name as raw bytes, without the trailing NUL (no allocation).
        #[inline]
        pub fn name_as_bytes(&self) -> &[u8] {
            self.name.as_bytes()
        }
        /// The entry name as an [OsStr] (no allocation): what [Path::join] and
        /// the `std::fs` functions take, non-UTF-8 names included.
        #[inline]
        pub fn file_name_os(&self) -> &OsStr {
            OsStr::from_bytes(self.name_as_bytes())
        }
        /// Lossily converts the original `Cstr` entry name to a `String`.
        /// If you need the original name, use `file_name()` instead.
        #[inline]
        pub fn name(&self) -> String {
            self.file_name().to_string_lossy().into_owned()
        }

        /**
        The entry's path below `dir`, the path of the directory it was listed
        in: a plain join, nothing is checked. For a walker that knows where
        it is - `EntryExt::path()` resolves the directory through procfs
        instead (a `readlink`, a `statx` and two allocations per call).
        */
        pub fn path_in(&self, dir: &Path) -> PathBuf {
            dir.join(self.file_name_os())
        }

        /// Return the file type of the entry as a [nix::dir::Type] enum,
        /// falling back to the stat (see `stat_ref()`) when `d_type` is `DT_UNKNOWN`.
        pub fn file_type(&self) -> Option<Type> {
            if let Some(entry_type) = self.d_type {
                Some(entry_type)
            } else {
                match self.mode() {
                    Some(mode) => EntryType(mode).entry_t(),
                    None => None, // couldn't stat the entry
                }
            }
        }

        /**
        Return the file type of the entry as a `u8` typenum: the kernel's
        `DT_*` value (see the `TYPENUM_*` constants). This is part of the
        stable state digest, so it is an explicit mapping rather than nix's
        enum discriminant. Unknown is [TYPENUM_UNKNOWN] (`DT_UNKNOWN`).
        */
        #[rustfmt::skip]
        pub fn typenum(&self) -> u8 {
            match self.file_type() {
                Some(Type::Fifo)            => TYPENUM_FIFO,
                Some(Type::CharacterDevice) => TYPENUM_CHR,
                Some(Type::Directory)       => TYPENUM_DIR,
                Some(Type::BlockDevice)     => TYPENUM_BLK,
                Some(Type::File)            => TYPENUM_REG,
                Some(Type::Symlink)         => TYPENUM_LNK,
                Some(Type::Socket)          => TYPENUM_SOCK,
                None                        => TYPENUM_UNKNOWN,
            }
        }

        #[inline]
        pub fn is_file(&self) -> bool {
            matches!(self.file_type(), Some(Type::File))
        }
        #[inline]
        pub fn is_dir(&self) -> bool {
            matches!(self.file_type(), Some(Type::Directory))
        }
        #[inline]
        pub fn is_symlink(&self) -> bool {
            matches!(self.file_type(), Some(Type::Symlink))
        }
        #[inline]
        pub fn is_block(&self) -> bool {
            matches!(self.file_type(), Some(Type::BlockDevice))
        }
        #[inline]
        pub fn is_char(&self) -> bool {
            matches!(self.file_type(), Some(Type::CharacterDevice))
        }
        #[inline]
        pub fn is_sock(&self) -> bool {
            matches!(self.file_type(), Some(Type::Socket))
        }
        #[inline]
        pub fn is_fifo(&self) -> bool {
            matches!(self.file_type(), Some(Type::Fifo))
        }
    };
}

/**
A directory entry, aiming to be closely compatible with the
[std::fs::DirEntry] API. Built from a record of the directory (or from a
[nix::dir::Entry]) without keeping it: the name (inline when short), the
inode and `d_type` are copied out at construction. That keeps an entry at ~80 bytes (v0.4 carried the
whole 280-byte `dirent`, ~440 bytes in all) and short names off the heap,
so the lookahead buffer and `Vec` sorts stay cheap to
move through. `file_name()`, `ino()` and `d_type()` cover what the old
`Deref<Target = Entry>` exposed.

Notable differences to `std`:
- `metadata()` is replaced with `stat()`, and we return a [libc::stat] struct
- `file_type()` is replaced with a custom implementation, which uses `fstatat()`
  if the file type is not available in the `dirent` struct
- the stat result is cached in a `OnceLock` (boxed, to keep the entry
  compact) to avoid calling `fstatat()` multiple times for the same entry.

The `'h` lifetime ties each entry to the [DirHandle] that produced it via
a [BorrowedFd]: the parent handle's directory fd must remain open for as
long as the entry exists, which the borrow checker enforces. Collecting
entries into a `Vec` keeps the handle borrowed for the lifetime of the
vec, so use-after-close zombies are not constructible from safe code.
*/
#[derive(Clone)]
pub struct EntryExt<'h> {
    name: EntryName,
    ino: u64,
    /// `d_type` as reported by `readdir`; `None` when `DT_UNKNOWN`
    d_type: Option<Type>,
    dirfd: BorrowedFd<'h>,
    /// lazily cached `fstatat` result; `Some(None)` = stat failed
    stat: OnceLock<Option<Box<libc::stat>>>,
}

impl<'h> Eq for EntryExt<'h> {}

/// Hand-written so that the `name` and `stat` fields print usefully.
impl<'h> Debug for EntryExt<'h> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("EntryExt")
            .field("name", &self.file_name())
            .field("ino", &self.ino)
            .field("d_type", &self.d_type)
            .field("dirfd", &self.dirfd.as_raw_fd())
            // None: not statted yet; Some(false): stat() failed
            .field("statted", &self.stat.get().map(Option::is_some))
            .finish()
    }
}

impl<'h> EntryExt<'h> {
    /**
    Create an `EntryExt` from a [nix::dir::Entry] and its parent directory
    fd. Only the name, inode and `d_type` are copied out; the `Entry` is
    not retained (see the type docs).
    */
    #[instrument(level = "trace", skip(entry), fields(name = ?entry.file_name()))]
    pub fn new(entry: &Entry, dirfd: BorrowedFd<'h>) -> Self {
        Self {
            name: EntryName::new(entry.file_name()),
            ino: entry.ino(),
            d_type: entry.file_type(),
            dirfd,
            stat: OnceLock::new(),
        }
    }

    /// An entry from a record of the directory `dirfd`, as `getdents64` gave it.
    #[inline]
    fn from_record(record: &DirRecord<'_>, dirfd: BorrowedFd<'h>) -> Self {
        Self {
            name: EntryName::from_with_nul(record.name),
            ino: record.ino,
            d_type: d_type_of(record.d_type),
            dirfd,
            stat: OnceLock::new(),
        }
    }

    /// Create a new `EntryExt` and also `stat()` it before returning it.
    pub fn new_statted(entry: &Entry, dirfd: BorrowedFd<'h>) -> Self {
        let new_e: EntryExt<'h> = Self::new(entry, dirfd);
        new_e.stat();
        new_e
    }

    entry_accessors!();

    /**
    The cached [libc::stat] of the entry by reference, taken with one
    `fstatat` (never following a symlink) on first use: `stat()` without
    the 144-byte copy, for reading a field or two. Every field accessor
    goes through this. `None` if the entry cannot be stat()ed - cached as
    well, so a failing stat is not retried.
    */
    pub fn stat_ref(&self) -> Option<&libc::stat> {
        self.stat
            .get_or_init(|| {
                fstatat(self.dirfd, self.file_name(), AtFlags::AT_SYMLINK_NOFOLLOW)
                    .ok()
                    .map(Box::new)
            })
            .as_deref()
    }

    /// Refresh and return the stat result for the entry.
    pub fn stat_refresh(&mut self) -> Option<libc::stat> {
        self.stat.take();
        self.stat()
    }

    /// Open this entry as a [std::fs::File] with the given flags, beneath its directory.
    fn open(&self, flags: OFlag) -> io::Result<File> {
        openat_how(self.dirfd, self.file_name(), flags, ResolveFlag::RESOLVE_BENEATH).map(File::from)
    }

    /**
    Open this entry for reading as a [std::fs::File] object.

    A symlink is followed as long as its target stays beneath the
    directory (`x -> sub/file`); one leading out of it fails with `EXDEV`.
    To refuse every symlink, use `read_nofollow()`.
    */
    pub fn read(&self) -> io::Result<File> {
        self.open(OFlag::O_RDONLY)
    }

    /// Open this entry for read+write as a [std::fs::File] object.
    /// Symlinks are followed as in `read()`.
    pub fn write(&self) -> io::Result<File> {
        self.open(OFlag::O_RDWR)
    }

    /**
    Open this entry for reading without ever following a symlink: see
    [read_nofollow_at]. For files that may be hostile, where `read()`
    would let a symlink planted (or swapped in) beneath the directory
    redirect the read to another file.
    */
    pub fn read_nofollow(&self) -> io::Result<File> {
        read_nofollow_at(self.dirfd, self.file_name())
    }

    /**
    Open this entry for reading if it is a regular file: see
    [open_regular_at]. The `fstat` of the opened file also fills the
    entry's cached stat if it was not taken yet, so a later `stat()`,
    `len()` or `mtime()` costs no syscall.
    */
    pub fn open_regular(&self) -> io::Result<(File, libc::stat)> {
        let (file, st) = open_regular_at(self.dirfd, self.file_name())?;
        // `set()` would box the stat only to drop it again when one is cached
        self.stat.get_or_init(|| Some(Box::new(st)));
        Ok((file, st))
    }

    /**
    The target of this entry if it is a symlink (`readlinkat`: no path
    resolution, no procfs), as the raw bytes the link holds - a relative
    target stays relative to this directory, and nothing says whether it
    resolves, or where to. `EINVAL` for an entry that is not a symlink.
    */
    pub fn read_link(&self) -> io::Result<OsString> {
        Ok(readlinkat(self.dirfd, self.file_name())?)
    }

    /**
    Remove this entry from its directory: [rmdir_at] if it is a directory
    (which must be empty), [unlink_at] otherwise - the entry itself, so a
    symlink is removed, never its target. The kind is decided from the
    entry's known type (`d_type`, or the stat), and the kernel checks it
    again: an entry swapped for one of the other kind since the listing
    fails with `EISDIR` / `ENOTDIR` rather than being removed. The
    handle's stored [DirectoryState] is not updated.
    */
    pub fn remove(&self) -> io::Result<()> {
        match self.is_dir() {
            true => rmdir_at(self.dirfd, self.file_name()),
            false => unlink_at(self.dirfd, self.file_name()),
        }
    }

    /**
    Rename this entry to `new_name` in the directory `new_dirfd` (its own
    directory for a rename in place): see [rename_at]. The entry itself
    keeps its old name - look the new one up, or list again.
    */
    pub fn rename_to<Fd: AsFd, P: ?Sized + NixPath>(
        &self,
        new_dirfd: Fd,
        new_name: &P,
        flags: RenameFlags,
    ) -> io::Result<()> {
        rename_at(self.dirfd, self.file_name(), new_dirfd, new_name, flags)
    }

    /**
    `statx(2)` of this entry, never following a symlink: see [statx_at].
    For what the cached `stat()` does not carry - the birth time above
    all. Not cached: one syscall per call.
    */
    pub fn statx(&self, mask: u32) -> io::Result<libc::statx> {
        statx_at(self.dirfd, self.file_name(), mask)
    }

    /**
    Birth (creation) time of the entry, if it can be `statx`ed and the
    filesystem keeps one (see [birth_time]). One `statx` per call, not
    cached like `mtime()` and the others; the same precision caveat.
    */
    pub fn btime(&self) -> Option<TimeSinceEpoch> {
        let st: libc::statx = self.statx(libc::STATX_BTIME).ok()?;
        birth_time(&st).map(|(secs, nsecs)| stat_time(secs, nsecs))
    }

    /**
    [Self::open_regular], with a `statx` of the opened file instead of the
    `fstat`: see [open_regular_statx_at]. The entry's cached stat is
    left alone, as a `statx` is not a `stat`.
    */
    pub fn open_regular_statx(&self, mask: u32) -> io::Result<(File, libc::statx)> {
        open_regular_statx_at(self.dirfd, self.file_name(), mask)
    }

    /**
    Open this entry as a new [DirHandle], if it is a directory: see
    [DirHandle::open_at]. Descending into a subdirectory this way needs
    neither procfs nor path re-resolution - the natural primitive for
    recursive tree scans. Fails with `ENOTDIR` on non-directories,
    symlinks included.

    Unlike `read()`, it never follows a symlink, not even one that stays
    beneath the parent: a walker would otherwise recurse forever through
    `loop -> .`, or descend into a sibling subtree when a directory is
    swapped for a symlink between `readdir` and this call (the race class
    of std's CVE-2022-21658). An entry that is a directory when opened
    here is the directory that gets opened.
    */
    pub fn open_dir(&self) -> io::Result<DirHandle> {
        DirHandle::open_at(self.dirfd, self.file_name())
    }

    /**
    This relies on proc filesystem being available due to the use of
    `/proc/self/fd` to resolve the parent directory by file descriptor.

    The entry name is joined as raw bytes ([OsStr]), so non-UTF-8 file
    names resolve to their real paths instead of a lossy approximation.
    Fails with `NotFound` if the parent directory has been deleted.
    */
    pub fn path(&self) -> io::Result<PathBuf> {
        let link: PathBuf = proc_fd_path(self.dirfd.as_raw_fd())?;
        Ok(link.join(self.file_name_os()))
    }

    /**
    This entry without its directory fd, as an [EntryOwned] that outlives
    the handle: the name, inode and `d_type`, and the stat as cached so
    far (if any; stat first for an entry whose size or times will be
    wanted later, since the detached entry can fetch nothing more).
    `into_detached()` moves instead of cloning.
    */
    pub fn detach(&self) -> EntryOwned {
        self.clone().into_detached()
    }

    /// [Self::detach], consuming the entry (no clone of the name or stat).
    pub fn into_detached(self) -> EntryOwned {
        EntryOwned {
            name: self.name,
            ino: self.ino,
            d_type: self.d_type,
            stat: self.stat,
        }
    }
}

/* --------------------------------- */

/**
NOTE: equality is defined over `(name, inode, parent dirfd)` - explicit
fields only. Historical note: up to nix 0.30, `nix::dir::Entry` wrapped
the raw dirent that `readdir_r` filled into a `MaybeUninit` buffer (only
`d_reclen` bytes initialized), while libc's derived comparison read the
full 256-byte `d_name` array (plus `d_off`/`d_reclen`) - i.e.
uninitialized garbage, so the same logical entry read twice could compare
unequal. nix 0.31's `Entry` owns plain fields, but copying ours out in
`new()` keeps `EntryExt` independent of how nix represents an entry.
*/
impl<'h> PartialEq for EntryExt<'h> {
    fn eq(&self, other: &Self) -> bool {
        self.name_as_bytes() == other.name_as_bytes()
            && self.ino() == other.ino()
            && self.dirfd.as_raw_fd() == other.dirfd.as_raw_fd()
    }
}

impl<'h> Ord for EntryExt<'h> {
    /**
    Primarily by name (which is unique within a directory); inode and
    parent dirfd act as tie-breakers so the total order is consistent
    with [PartialEq] - `cmp() == Equal` if and only if `eq()`.
    */
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.name_as_bytes()
            .cmp(other.name_as_bytes())
            .then_with(|| self.ino().cmp(&other.ino()))
            .then_with(|| self.dirfd.as_raw_fd().cmp(&other.dirfd.as_raw_fd()))
    }
}

impl<'h> PartialOrd for EntryExt<'h> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<'h> Hash for EntryExt<'h> {
    /**
    Hashes `(name, inode)` - a subset of the [PartialEq] fields, so the
    `Hash`/`Eq` contract holds. The dirfd is deliberately omitted: hashing
    it would invalidate hashes whenever the directory is reopened under a
    different fd.

    NOTE: this method will **not** produce stable hashes across processes
    due to the standard `hash()` implementation's SipHash algorithm.
    Use `xxh3()` instead.
    */
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.name_as_bytes().hash(state);
        self.ino().hash(state);
    }
}

impl<'h> Xxh3Hashable for EntryExt<'h> {
    fn xxh3<H: Hasher>(&self, state: &mut H) {
        entry_xxh3(state, self.name_as_bytes(), self.ino, self.typenum());
    }

    /**
    Two one-shot xxh3 passes: the name on its own, then that digest (xor
    typenum) together with the inode - 16 bytes, which [QuickXxh3Hasher]
    hashes from registers. The name is never copied, and no streaming
    hasher is set up per entry: ~5 ns for typical names, ~2.5x faster than
    laying `(name, ino, typenum)` out in a buffer and hashing that once.

    Every input goes through xxh3's full mixing. Seeding a single pass over
    the name with the inode would be faster still (~3 ns), but for names of
    up to 8 bytes xxh3 applies the seed by xor/add ahead of a bijective
    finalizer, so a name change could be cancelled out by a matching inode
    change. The xor of typenum into the name digest is injective, so a type
    change alone always changes the digest.

    NOTE: not the value that `xxh3()` streams into a hasher (the trait does
    not require that); [DirectoryState] digests use only this one.
    */
    #[inline]
    fn xxh3_digest(&self) -> u64 {
        entry_digest(self.name_as_bytes(), self.ino, self.typenum())
    }
}

/// The streaming `xxh3()` of an entry, borrowed or detached.
#[inline]
fn entry_xxh3<H: Hasher>(state: &mut H, name: &[u8], ino: u64, typenum: u8) {
    state.write(name);
    state.write_u64(ino);
    state.write_u8(typenum);
}

/// The one-shot `xxh3_digest()` of an entry, borrowed or detached: the
/// scheme is described on [EntryExt]'s [Xxh3Hashable] impl.
#[inline]
fn entry_digest(name: &[u8], ino: u64, typenum: u8) -> u64 {
    let mut hasher: QuickXxh3Hasher = QuickXxh3Hasher::new();
    hasher.write_u64(hash_bytes(name) ^ typenum as u64);
    hasher.write_u64(ino);
    hasher.finish()
}

/* --------------------------------- */

/**
An entry detached from its directory: [EntryExt] without the borrowed
directory fd, so it can outlive the handle that listed it - sent to
another thread, kept in a tree, compared with a later listing. It
carries what the listing gave (name, inode, `d_type`) and the stat that
was cached when it was detached, if one was taken; nothing more can be
fetched, as there is no directory to `fstatat` against: `stat_ref()` and
the accessors answer from that cache alone, and `file_type()` falls back
to it rather than to a syscall. `attach(dirfd)` makes it an [EntryExt]
of a directory fd again (an `O_PATH` fd from `path_fd()`, say), cache
intact, with the opens and the lazy stat back.

Equality, ordering and hashing are over `(name, inode)` - what
[EntryExt] uses, minus the dirfd - and `xxh3_digest()` is the same value
as the borrowed entry's, so a detached listing can be digested too.
*/
#[derive(Clone)]
pub struct EntryOwned {
    name: EntryName,
    ino: u64,
    /// `d_type` as reported by `readdir`; `None` when `DT_UNKNOWN`
    d_type: Option<Type>,
    /// the stat cached at detach time; `Some(None)` = it had failed
    stat: OnceLock<Option<Box<libc::stat>>>,
}

impl EntryOwned {
    entry_accessors!();

    /// The [libc::stat] cached when the entry was detached, by reference.
    /// `None` if none was taken by then, or if that stat had failed.
    pub fn stat_ref(&self) -> Option<&libc::stat> {
        self.stat.get().and_then(Option::as_deref)
    }

    /// Back to an [EntryExt] of the directory `dirfd` (which must be the
    /// directory the entry was listed in, for its name to mean the same).
    pub fn attach<'h>(self, dirfd: BorrowedFd<'h>) -> EntryExt<'h> {
        EntryExt {
            name: self.name,
            ino: self.ino,
            d_type: self.d_type,
            dirfd,
            stat: self.stat,
        }
    }
}

impl Eq for EntryOwned {}

impl PartialEq for EntryOwned {
    fn eq(&self, other: &Self) -> bool {
        self.name_as_bytes() == other.name_as_bytes() && self.ino == other.ino
    }
}

impl Ord for EntryOwned {
    /// By name, inode as the tie-breaker: consistent with [PartialEq].
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.name_as_bytes()
            .cmp(other.name_as_bytes())
            .then_with(|| self.ino.cmp(&other.ino))
    }
}

impl PartialOrd for EntryOwned {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Hash for EntryOwned {
    /// `(name, inode)`: the same fields as [EntryExt] hashes.
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.name_as_bytes().hash(state);
        self.ino.hash(state);
    }
}

impl Xxh3Hashable for EntryOwned {
    fn xxh3<H: Hasher>(&self, state: &mut H) {
        entry_xxh3(state, self.name_as_bytes(), self.ino, self.typenum());
    }

    /// The same value as the borrowed entry's: see [EntryExt]'s impl.
    #[inline]
    fn xxh3_digest(&self) -> u64 {
        entry_digest(self.name_as_bytes(), self.ino, self.typenum())
    }
}

impl Debug for EntryOwned {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("EntryOwned")
            .field("name", &self.file_name())
            .field("ino", &self.ino)
            .field("d_type", &self.d_type)
            // None: never statted; Some(false): the stat had failed
            .field("statted", &self.stat.get().map(Option::is_some))
            .finish()
    }
}

/* ######################################################################### */

/**
The type of change detected in a directory, if any.

`DirNum` or `FileNum` change also implies a change of `DirHash` or `FileHash`,
respectively, but the reverse is not true. But since we first check for
`DirNum` and `FileNum` changes, that doesn't matter.
*/
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum StateChange {
    Unchanged,
    /// Directory count change: positive = directories added since the previous
    /// snapshot, negative = removed.
    DirNum(i64),
    /// File count change: positive = files added since the previous snapshot,
    /// negative = removed.
    FileNum(i64),
    /// Same directory count, but hash of dir entries has changed
    DirHash,
    /// Same file count, but hash of file entries has changed
    FileHash,
}

impl StateChange {
    pub fn is_same(&self) -> bool {
        matches!(self, StateChange::Unchanged)
    }
}

/* --------------------------------- */

/**
The directory's own mtime and ctime as `fstat` reported them just before
a snapshot pass, exact to the nanosecond (no `f64` rounding). Both come
from the filesystem's clock - the server's, on NFS / SMB / FUSE - so
comparing two stamps is immune to skew between that clock and ours, and
to a stale client attribute cache, unlike comparing a stamp with the
local wall clock.
*/
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DirStamp {
    mtime: (i64, i64),
    ctime: (i64, i64),
}

impl DirStamp {
    /// Stamp an open directory; `None` if it cannot be `fstat`ed.
    fn of<Fd: AsFd>(fd: Fd) -> Option<Self> {
        fstat(fd).ok().map(|st: libc::stat| Self::from(&st))
    }

    /**
    Whether this stamp is clearly older than `when`, the wall-clock start
    of the pass it was taken for. Only then does an unchanged stamp prove
    an unchanged directory: a change within the stamp's own timestamp
    granule would not have moved it (see [MTIME_SLACK_SECS]).
    */
    fn settled_before(&self, when: &TimeSinceEpoch) -> bool {
        let (secs, nsecs) = self.mtime.max(self.ctime);
        stat_time(secs, nsecs).get() + MTIME_SLACK_SECS < when.get()
    }
}

impl From<&libc::stat> for DirStamp {
    fn from(st: &libc::stat) -> Self {
        Self {
            mtime: (st.st_mtime, st.st_mtime_nsec),
            ctime: (st.st_ctime, st.st_ctime_nsec),
        }
    }
}

/* --------------------------------- */

/**
This struct holds the state of a directory for change detection.

With the `serde` feature it serializes as its content fields plus
`when` (`f64` seconds); `stamp` is skipped, so a deserialized state has
none and the first `state_changed_fast()` on it runs the full comparison
(which records a fresh stamp) - the `(mtime, ctime)` would be comparable
across processes, but not necessarily with the clock of wherever the
state was stored. The digests themselves are stable across processes by
design, within a digest-scheme version (see `doc/design/state-tracking.md`).
*/
#[derive(Clone, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct DirectoryState {
    dirs: usize,
    files: usize,
    hash_d: u64,
    hash_f: u64,
    when: Option<TimeSinceEpoch>,
    /// the directory's own timestamps at the start of the pass
    #[cfg_attr(feature = "serde", serde(skip))]
    stamp: Option<DirStamp>,
}

impl DirectoryState {
    /**
    Build the state of one complete pass from its digest folds. `when`
    and `stamp` were both taken before the pass's first `readdir`. The
    single constructor keeps the lazy in-iterator path and
    `directory_state()` from drifting apart.
    */
    fn from_pass(
        dirs: &DigestFold,
        files: &DigestFold,
        when: TimeSinceEpoch,
        stamp: Option<DirStamp>,
    ) -> Self {
        Self {
            dirs: dirs.len(),
            files: files.len(),
            hash_d: dirs.finish(),
            hash_f: files.finish(),
            when: Some(when),
            stamp,
        }
    }

    /**
    Update the state object with new values if they differ. The
    snapshot metadata (`when`, `stamp`) always moves on: a stamp left
    behind would never match the directory again and would silently
    disable the `state_changed_fast()` pre-check.
    */
    fn update(&mut self, state: DirectoryState) {
        match self == &state {
            true => {
                self.when = state.when;
                self.stamp = state.stamp;
            }
            false => *self = state,
        }
    }

    /**
    Compare two states and return the type of change as a [StateChange] enum.
    `self` is the previous snapshot; `other` is the newer one. The first
    change seen is returned, so `DirNum` or `FileNum` change implies
    a `DirHash` or `FileHash` change, respectively.

    Count deltas are signed as `other - self`, so a positive value means
    entries were added since `self` and a negative value means removed.
    */
    pub fn change(&self, other: &Self) -> StateChange {
        if self.dirs != other.dirs {
            return StateChange::DirNum(other.dirs as i64 - self.dirs as i64);
        }
        if self.files != other.files {
            return StateChange::FileNum(other.files as i64 - self.files as i64);
        }
        if self.hash_d != other.hash_d {
            return StateChange::DirHash;
        }
        if self.hash_f != other.hash_f {
            return StateChange::FileHash;
        }
        StateChange::Unchanged
    }

    /// Combined hash of directory and file entry hashes.
    pub fn hash_all(&self) -> u64 {
        self.hash_d.rotate_left(32) ^ self.hash_f
    }

    /// Number of directory entries (`.` and `..` excluded) in the snapshot.
    #[inline]
    pub fn dirs(&self) -> usize {
        self.dirs
    }

    /// Number of non-directory entries in the snapshot, those of
    /// undeterminable type included.
    #[inline]
    pub fn files(&self) -> usize {
        self.files
    }

    /**
    Stable combined digest of the directory entries: the same set of
    `(name, inode, type)` always folds to the same value, in any `readdir`
    order and across processes (see `doc/design/state-tracking.md` for
    the scheme and its version boundaries). A fingerprint, not a
    cryptographic commitment.
    */
    #[inline]
    pub fn hash_dirs(&self) -> u64 {
        self.hash_d
    }

    /// Stable combined digest of the non-directory entries; see `hash_dirs()`.
    #[inline]
    pub fn hash_files(&self) -> u64 {
        self.hash_f
    }

    /**
    When the snapshot was taken: the start of the pass that produced it,
    before its first `readdir`. `None` for a never-populated state, i.e.
    one that holds no snapshot at all.
    */
    #[inline]
    pub fn when(&self) -> Option<TimeSinceEpoch> {
        self.when
    }

    /// Whether this state holds a snapshot (a complete pass has produced it).
    #[inline]
    pub fn is_populated(&self) -> bool {
        self.when.is_some()
    }
}

impl Eq for DirectoryState {}

impl PartialEq for DirectoryState {
    fn eq(&self, other: &Self) -> bool {
        self.dirs == other.dirs
            && self.files == other.files
            && self.hash_d == other.hash_d
            && self.hash_f == other.hash_f
    }
}

impl Hash for DirectoryState {
    /**
    `when` and `stamp` are excluded to uphold the `Hash`/`Eq` contract:
    [PartialEq] above compares only the content fields, so equal states
    must produce equal hashes regardless of when their snapshots were taken.
    */
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.dirs.hash(state);
        self.files.hash(state);
        self.hash_d.hash(state);
        self.hash_f.hash(state);
    }
}

impl Debug for DirectoryState {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(
            f,
            "DirectoryState {{ dirs: {d}, files: {f}, hash_d: 0x{hd:x}, hash_f: 0x{hf:x}, when: {w} }}",
            d = self.dirs,
            f = self.files,
            hd = self.hash_d,
            hf = self.hash_f,
            w = match &self.when {
                Some(t) => t.to_debug(),
                None => "<uninit>".to_string(),
            },
        )
    }
}

impl Display for DirectoryState {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(
            f,
            "DirectoryState {{ dirs: {d}, files: {f} ({w}) }}",
            d = self.dirs,
            f = self.files,
            w = match &self.when {
                Some(t) => t.to_display(),
                None => "<uninit>".to_string(),
            },
        )
    }
}

/* ######################################################################### */

// Convenience type alias.
type EntryVec<'h> = EnhVec<EntryExt<'h>>;

/**
An open handle to a directory: its file descriptor, read with
`getdents64` directly - no libc `DIR` stream, so a handle owns no heap,
and an open, a listing and the close are four syscalls. The aim
is to be somewhat compatible with the [std::fs::ReadDir] API, with the
following notable differences / enhancements:

- `iter_sorted()` sorts the returned entries alphabetically
- `iter()` can be called multiple times: each pass starts at the beginning
- `path()` returns the canonicalized path of the directory
  (relies on procfs being available)
- change detection in the directory (or parts therein) is facilitated by:
  - numbers of directories and files are cached
  - (stable) hashes of directory and file entries are cached

NOTE: the counts and hashes are updated when the directory is iterated for
the first time, or when asked for explicitly, but they are **not** updated
automatically if the directory is changed externally.

NOTE: listing takes `&mut self`, as the read position belongs to the fd:
two passes over one handle at once would read past each other. What
takes `&self` (the stats, the opens and the mutators beneath it) works
on the fd alone and may be shared.
*/
#[derive(Debug)]
pub struct DirHandle {
    fd: OwnedFd,
    state: DirectoryState,
    /// whether this filesystem's directory timestamps follow its entries:
    /// asked once, by the first `state_changed_fast()` (see [STAMPLESS_FS])
    stamps: Option<bool>,
    /**
    Whether the fd's read position may be off the start of the directory:
    set by the first read of every pass, so that the next pass rewinds
    (one `lseek`) before it reads. A handle that is listed once never
    pays for a rewind.
    */
    moved: bool,
}

impl DirHandle {
    /// Open a directory by path (anything path-like: `&str`, `&Path`,
    /// `PathBuf`, `&OsStr`) and return its handle object.
    #[instrument(level = "trace", skip(path), fields(path = ?path.as_ref()))]
    pub fn new<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        Ok(Self::from_dir_fd(get_dir_handle(path.as_ref())?))
    }

    /**
    Construct a [DirHandle] from an already-open directory file descriptor
    (e.g. one returned by `openat` / `openat2`). Takes ownership: the fd
    is closed when the handle drops, and also when construction fails.
    Fails with `ENOTDIR` if the fd does not refer to a directory, and with
    `EBADF` for an `O_PATH` fd (which cannot be listed). The directory is
    listed from its start, wherever the fd's read position was; an fd
    that shares its open file description with another reader (a `dup`)
    still shares the position with it afterwards, so hand over one that
    nothing else reads.
    */
    pub fn from_fd(fd: OwnedFd) -> io::Result<Self> {
        // the early returns drop, and thereby close, the fd
        if !EntryType(fstat(&fd)?.st_mode).is_dir() {
            return Err(io::Error::from_raw_os_error(libc::ENOTDIR));
        }
        if OFlag::from_bits_retain(fcntl(&fd, FcntlArg::F_GETFL)?).contains(OFlag::O_PATH) {
            return Err(io::Error::from_raw_os_error(libc::EBADF));
        }
        /*
        The fd comes with the read position of its open file description,
        which whoever had it before (or a `dup` of it) may have moved: the
        first pass would start from there, end cleanly, and be finalised as
        the directory's state. So that pass rewinds like a second one. Our
        own opens are fresh and do not.
        */
        let mut handle: Self = Self::from_dir_fd(fd);
        handle.moved = true;
        Ok(handle)
    }

    /// Wrap a directory fd we opened ourselves, with `O_DIRECTORY` and
    /// without `O_PATH`: listable, and at its start. Every constructor ends up here.
    fn from_dir_fd(fd: OwnedFd) -> Self {
        Self {
            fd,
            state: DirectoryState::default(),
            stamps: None,
            moved: false,
        }
    }

    /**
    Open the directory `name` in the directory `dirfd` (a [DirHandle], an
    `O_PATH` fd from `path_fd()`, or any other directory fd): `openat2`
    with `RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS` and `O_DIRECTORY`,
    `O_NOFOLLOW`, `O_NONBLOCK`, `O_CLOEXEC`. Fails with `ENOTDIR` if
    `name` is not a directory or is a symlink to one, and with `ELOOP`
    for a symlink in an inner component, should `name` hold several.

    This is [EntryExt::open_dir] for when the entry itself is no longer at
    hand, only its directory and its name.
    */
    pub fn open_at<Fd: AsFd, P: ?Sized + NixPath>(dirfd: Fd, name: &P) -> io::Result<Self> {
        Ok(Self::from_dir_fd(openat_how(dirfd, name, DIR_OPEN_FLAGS, RESOLVE_NO_LINKS)?))
    }

    /**
    Open the directory at `rel`, a relative path below the directory
    `dirfd`, with no symlink in any of its components (`ELOOP` if there
    is one) and nothing above `dirfd` reachable. `rel` may be longer than
    `PATH_MAX`: it is then resolved in chunks, each but the last opened as
    an `O_PATH` fd to resolve the next one from. An empty `rel` (or `.`)
    opens `dirfd` itself again, as a new handle.

    Fails with `InvalidInput` for an absolute `rel` or one with a `..`
    component: chunks are each resolved beneath their own fd, so a `..`
    could climb out of `dirfd` across a chunk boundary.
    */
    pub fn open_beneath<Fd: AsFd>(dirfd: Fd, rel: &Path) -> io::Result<Self> {
        let (held, last): (Option<OwnedFd>, Vec<u8>) = resolve_beneath(dirfd.as_fd(), rel)?;
        let at: BorrowedFd = held.as_ref().map_or(dirfd.as_fd(), |fd: &OwnedFd| fd.as_fd());
        Self::open_at(at, last.as_slice())
    }

    /// A new `O_PATH` fd of this directory that outlives the handle: see [path_fd_at].
    pub fn path_fd(&self) -> io::Result<OwnedFd> {
        path_fd_at(self, DOT1)
    }

    /**
    A second, independent handle on this directory: `.` reopened through
    `openat2` ([DirHandle::open_at]), not a `dup` - a duplicated fd
    shares the open file description and with it the read position, so
    two listings on one would read past each other. The new handle
    has its own fd, its own position and an empty [DirectoryState]: for
    another thread, or for a listing while this handle's entries are
    still borrowed. Needs read permission on the directory, as `new()`.
    */
    pub fn try_clone(&self) -> io::Result<Self> {
        Self::open_at(self, DOT1)
    }

    /**
    The entry `name` of this directory without listing it: one `fstatat`
    (never following a symlink), which supplies the inode and the type
    and fills the entry's stat cache, so `file_type()`, `len()` and the
    rest then cost nothing. `d_type()` is derived from that stat here,
    where a listed entry carries what `readdir` said. `NotFound` if there
    is no such entry.

    The inode is `st_ino`, where a listed entry has `d_ino`. The two are
    the same number except on a mount point (and on some overlay
    filesystems): there the listing names the directory the mount covers
    and the stat the root of what is mounted, so the looked-up entry does
    not equal the listed one, nor digest like it. `dev()` other than the
    directory's own tells such an entry apart.

    `name` is one name, as a listing yields it - not a path: `.`, `..`,
    an empty name or one with a `/` fail with `InvalidInput`.
    */
    pub fn lookup<P: ?Sized + NixPath>(&self, name: &P) -> io::Result<EntryExt<'_>> {
        let dirfd: BorrowedFd<'_> = self.fd.as_fd();
        with_entry_name(name, |name: &CStr| {
            let st: libc::stat = fstatat(dirfd, name, AtFlags::AT_SYMLINK_NOFOLLOW)?;
            Ok(EntryExt {
                name: EntryName::new(name),
                ino: st.st_ino,
                d_type: EntryType(st.st_mode).entry_t(),
                dirfd,
                stat: OnceLock::from(Some(Box::new(st))),
            })
        })
    }

    /**
    Create the directory `name` in this directory (`mkdirat`; `mode`
    is masked by the umask): see [mkdir_at]. `AlreadyExists` if there is
    an entry of that name. The new directory is not opened; `open_at()`
    or `lookup(name)?.open_dir()` does that.
    */
    pub fn mkdir<P: ?Sized + NixPath>(&self, name: &P, mode: Mode) -> io::Result<()> {
        mkdir_at(self, name, mode)
    }

    /// Remove the non-directory entry `name` of this directory: see [unlink_at].
    pub fn unlink<P: ?Sized + NixPath>(&self, name: &P) -> io::Result<()> {
        unlink_at(self, name)
    }

    /// Remove the empty directory `name` of this directory: see [rmdir_at].
    pub fn rmdir<P: ?Sized + NixPath>(&self, name: &P) -> io::Result<()> {
        rmdir_at(self, name)
    }

    /**
    Rename the entry `name` of this directory to `new_name` in the
    directory `new_dirfd` (this handle again for a rename in place):
    see [rename_at] for the flags and the failure modes.
    */
    pub fn rename<Fd: AsFd, P1: ?Sized + NixPath, P2: ?Sized + NixPath>(
        &self,
        name: &P1,
        new_dirfd: Fd,
        new_name: &P2,
        flags: RenameFlags,
    ) -> io::Result<()> {
        rename_at(self, name, new_dirfd, new_name, flags)
    }

    /// Our file descriptor as a [DirFd] object.
    pub fn fd(&self) -> DirFd {
        self.fd.as_raw_fd().into()
    }

    /**
    This relies on proc filesystem being available due to the use of
    `/proc/self/fd` to resolve the path by file descriptor. Fails with
    `NotFound` once the directory has been deleted (`rmdir`), even though
    the handle itself stays open and iterable (as empty).
    */
    pub fn path(&self) -> io::Result<PathBuf> {
        proc_fd_path(self.fd.as_raw_fd())
    }

    /// Stored state of the directory as a [DirectoryState] object.
    pub fn state(&self) -> &DirectoryState {
        &self.state
    }

    /**
    Current state of the directory as a [DirectoryState] object.

    Does **not** touch the stored state - use `state_changed()` for that.
    Returns an error if a `readdir` failure cuts the listing short, since
    a partial listing must not masquerade as the directory's state.
    */
    pub fn state_current(&mut self) -> io::Result<DirectoryState> {
        directory_state(self)
    }

    /**
    Whether the state has changed. Also updates the stored state if so.

    The first call (or the first after an error) establishes the baseline
    and returns `false`. On a `readdir` error the stored state is left
    untouched, so a failed pass cannot corrupt the baseline.
    */
    pub fn state_changed(&mut self) -> io::Result<bool> {
        let first: bool = self.state.when.is_none();
        let current: DirectoryState = self.state_current()?;
        let changed: StateChange = self.state.change(&current);
        self.state.update(current);
        Ok(!first && !changed.is_same())
    }

    /**
    Like `state_changed()`, but with a cheap timestamp pre-check.

    A directory's own mtime changes exactly when its entry list changes
    (add / remove / rename) - which is precisely what [DirectoryState]
    tracks. Every snapshot pass records the directory's mtime and ctime
    ([DirStamp]) before its first `readdir`. If a single `fstat` now
    returns exactly that stamp, and the stamp was already settled (older
    than the pass start by more than [MTIME_SLACK_SECS]), we report
    "unchanged" without re-listing and re-hashing every entry. Anything
    else - a moved timestamp, a racy or missing stamp - falls through to
    the full `state_changed()` comparison.

    The stamp is compared with a stamp, never with our wall clock: on
    NFS / SMB / FUSE both come from the server, so clock skew between the
    server and us, or a listing served from a stale attribute cache,
    cannot make a changed directory look "clearly older than the baseline"
    (which the previous wall-clock comparison could, permanently, since
    the pre-check never touches the stored state).

    Taking the stamp at the **start** of the pass matters too: a change
    landing mid-pass may or may not have been seen by `readdir`, but it
    does move the timestamps past the stamp and so forces the full check.

    NOTE: backdating the directory mtime (`touch -d` / `utimensat`) does
    **not** defeat the pre-check: any timestamp difference forces the full
    comparison, and those calls bump ctime as well (verified in the
    unit tests).

    NOTE: the premise holds on filesystems that keep files. It does not
    on procfs, sysfs, the cgroup filesystems and the other in-kernel
    views (`STAMPLESS_FS`), whose directories gain and lose entries with
    their timestamps standing still: there the pre-check is skipped and
    every call is a full `state_changed()`, decided by one `fstatfs` on
    the handle's first call. A FUSE filesystem is trusted to behave like
    a disk; one that does not needs `state_changed()`.
    */
    pub fn state_changed_fast(&mut self) -> io::Result<bool> {
        if let (Some(when), Some(stamp)) = (&self.state.when, &self.state.stamp) {
            let now: DirStamp = DirStamp::from(&self.stat()?);
            if now == *stamp && stamp.settled_before(when) && self.stamps_follow_entries() {
                return Ok(false);
            }
        }
        self.state_changed()
    }

    /**
    Whether this directory's timestamps move when its entries change
    (see [STAMPLESS_FS]): one `fstatfs`, remembered for the handle. A
    failing `fstatfs` is taken for "no", so the full comparison runs.
    */
    fn stamps_follow_entries(&mut self) -> bool {
        *self.stamps.get_or_insert_with(|| {
            // all-zero is a valid statfs, and the kernel fills it on success
            let mut st: libc::statfs = unsafe { mem::zeroed() };
            // SAFETY: the fd is ours and open, `st` a writable statfs for the call
            let rc: libc::c_int = unsafe { libc::fstatfs(self.fd.as_raw_fd(), &mut st) };
            // the magic numbers are 32 bits wide, the field's type differs per libc
            rc == 0 && !STAMPLESS_FS.contains(&(st.f_type as u32))
        })
    }

    /// `fstat()` the directory itself (not its entries).
    pub fn stat(&self) -> io::Result<libc::stat> {
        Ok(fstat(&self.fd)?)
    }

    /// `statx(2)` the directory itself (not its entries): see [fstatx].
    pub fn statx(&self, mask: u32) -> io::Result<libc::statx> {
        fstatx(&self.fd, mask)
    }

    /**
    Modification time of the directory itself. A directory's mtime
    changes when entries are added to, removed from or renamed within
    it (not when file contents change). See `EntryExt::mtime()` for
    the `f64` precision caveat.
    */
    pub fn mtime(&self) -> io::Result<TimeSinceEpoch> {
        let st: libc::stat = self.stat()?;
        Ok(stat_time(st.st_mtime, st.st_mtime_nsec))
    }

    /**
    The directory as `getdents64` gives it: every record as an
    [EntryExt], the special `.` and `..` included, in the kernel's order,
    and a read error as the `Err` item that ends the pass.

    ## Safety
    There is no memory-safety precondition here: the `&mut self` borrow
    already guarantees exclusive access to the fd's read position for the
    iterator's lifetime. The `unsafe` marker is a deliberate speed bump -
    it forces callers to acknowledge that they are bypassing the
    `.`/`..` filtering and the state tracking of the safe iterators.
    (Up to 0.7.3 this returned nix's `Peekable<Iter>` over a libc `DIR`
    stream, which the handle no longer has.)
    */
    pub unsafe fn raw_iter<'handle>(&'handle mut self) -> DirRawIter<'handle> {
        DirRawIter {
            inner: DirReader::new(self, false),
            reported: false,
        }
    }

    /**
    Run a closure on each record of the directory, as an [EntryExt]:
    lower-level but safe access to what `raw_iter()` yields. (Up to 0.7.3
    the closure took a [nix::dir::Entry]; `file_name()`, `ino()` and
    `file_type()` read the same on both.)

    NOTE: the special `.` and `..` entries will be processed as well.

    Iteration stops at the first read error, which is returned -
    skipping errors would loop forever on a persistently failing stream
    (e.g. `ESTALE`). The entries before it have been passed to `f` by
    then; they are not the whole directory.
    */
    pub fn for_each<'handle, F>(&'handle mut self, mut f: F) -> io::Result<()>
    where
        F: FnMut(&EntryExt<'handle>),
    {
        // SAFETY: no precondition (see `raw_iter()`); the dots are wanted here
        for entry in unsafe { self.raw_iter() } {
            f(&entry?);
        }
        Ok(())
    }

    /**
    This iterator does the following:
    - skips the special `.` and `..` entries
    - leaves the handle ready for another pass, which starts over
    - maintains a lookahead buffer to preferentially return directory
      entries before other entries (NOTE: not a guarantee)
    - yields entries even when their file type cannot be determined
      (`file_type()` returns `None`); the heuristic treats them as files
    - stops at the first `readdir` error (see `DirHandleIter::error()`)
    */
    pub fn iter(&'_ mut self) -> DirHandleIter<'_> {
        DirHandleIter::new(self, false)
    }

    /// Same as `iter()`, but also explicitly `stat()`s each entry.
    pub fn iter_stat(&'_ mut self) -> DirHandleIter<'_> {
        DirHandleIter::new(self, true)
    }

    /**
    A pass for callers that only want the entries: straight `readdir`
    order, **without** the dir-first lookahead of `iter()` and **without**
    state tracking - no [DirectoryState] is computed, so the pass costs no
    directory `fstat` and no per-entry digest. Meant for scanners that
    collect or partition the entries themselves and never ask this handle
    for `state()` / `state_changed()`, e.g. a one-shot recursive walk.

    Everything else is as in `iter()`: `.` and `..` are skipped, the
    next pass starts over, and a `readdir` error ends
    the pass (see `DirHandleIter::error()`).

    The handle's [DirectoryState] is left untouched; a later `iter()` or
    `state_changed()` still establishes it lazily.
    */
    pub fn iter_untracked(&'_ mut self) -> DirHandleIter<'_> {
        DirHandleIter::with_update(self, false, false).plain()
    }

    /**
    Return the directory entries as a tuple of directories and files.
    The booleans specify whether to include directories and/or files.
    Entries whose type cannot be determined count as files (non-dirs).

    A `readdir` error is returned instead of the entries read before it:
    part of a directory must not pass for the whole of it.
    */
    pub fn try_entries<'handle>(
        &'handle mut self,
        dirs: bool,
        files: bool,
    ) -> io::Result<(EntryVec<'handle>, EntryVec<'handle>)> {
        match self.entries_inner(dirs, files) {
            (d_vec, f_vec, None) => Ok((d_vec, f_vec)),
            (_, _, Some(errno)) => Err(errno.into()),
        }
    }

    /**
    [Self::try_entries] without the error: after a `readdir` error (`EIO`,
    `ESTALE` on NFS) the two vectors hold what was read before it, and
    nothing says so beyond a `warn!`. Kept for callers that have it.
    */
    #[deprecated(note = "a readdir error leaves a partial listing unmarked: use try_entries()")]
    pub fn entries<'handle>(
        &'handle mut self,
        dirs: bool,
        files: bool,
    ) -> (EntryVec<'handle>, EntryVec<'handle>) {
        let (d_vec, f_vec, _) = self.entries_inner(dirs, files);
        (d_vec, f_vec)
    }

    /// The listing behind `try_entries()` and `entries()`, with the
    /// `readdir` error that cut it short, if one did.
    fn entries_inner<'handle>(
        &'handle mut self,
        dirs: bool,
        files: bool,
    ) -> (EntryVec<'handle>, EntryVec<'handle>, Option<Errno>) {
        /*
        An established state knows the counts of the last tracked pass: a
        capacity hint (the directory may have changed since), which saves
        the doublings on a large directory. An empty handle sizes nothing.
        */
        let (n_dirs, n_files): (usize, usize) = match self.state.when {
            Some(_) => (self.state.dirs, self.state.files),
            None => (0, 0),
        };
        let mut d_vec: EntryVec<'handle> = EnhVec::new_with_capacity(if dirs { n_dirs } else { 0 });
        let mut f_vec: EntryVec<'handle> = EnhVec::new_with_capacity(if files { n_files } else { 0 });
        // everything gets partitioned (and usually sorted) afterwards, so
        // the dir-first lookahead of `iter()` would be wasted work here
        let mut iter: DirHandleIter<'handle> = DirHandleIter::new(self, false).plain();
        for entry in iter.by_ref() {
            match entry.file_type() {
                Some(Type::Directory) => {
                    if dirs {
                        d_vec.push(entry)
                    }
                }
                _ => {
                    if files {
                        f_vec.push(entry)
                    }
                }
            }
        }
        let error: Option<Errno> = iter.error();
        (d_vec, f_vec, error)
    }

    /**
    Return the directory entries as sorted tuples of directories and files.
    Names are unique within a directory, so no two entries compare equal
    and the unstable sort (no merge buffer) gives the stable sort's order.
    A `readdir` error is returned instead of a partial listing.
    */
    pub fn try_entries_sorted<'handle>(
        &'handle mut self,
    ) -> io::Result<(EntryVec<'handle>, EntryVec<'handle>)> {
        let (mut dirs, mut files) = self.try_entries(true, true)?;
        dirs.sort_unstable(Sorting::Ascending);
        files.sort_unstable(Sorting::Ascending);
        Ok((dirs, files))
    }

    /// [Self::try_entries_sorted] without the error: see `entries()`.
    #[deprecated(note = "a readdir error leaves a partial listing unmarked: use try_entries_sorted()")]
    pub fn entries_sorted<'handle>(&'handle mut self) -> (EntryVec<'handle>, EntryVec<'handle>) {
        let (mut dirs, mut files, _) = self.entries_inner(true, true);
        dirs.sort_unstable(Sorting::Ascending);
        files.sort_unstable(Sorting::Ascending);
        (dirs, files)
    }

    /**
    This iterator does the following:
    - skips the special `.` and `..` entries
    - returns directory entries before all other entries
    - sorts both entry lists alphabetically (separately)

    The whole directory is read before the first entry is yielded, so a
    `readdir` error has happened by then: ask `error()` on the iterator
    before trusting the listing as complete, as with `iter()`.
    */
    pub fn iter_sorted(&'_ mut self) -> DirHandleIterSorted<'_> {
        /*
        One vector, filled by one plain pass and sorted in two halves - not
        `entries_sorted()` plus an `append`, which copied every file entry
        once more into a second large allocation (fresh pages, and so page
        faults, whenever that one lands above glibc's mmap threshold).
        The capacity hint is as in `entries()`.
        */
        let hint: usize = match self.state.when {
            Some(_) => self.state.dirs + self.state.files,
            None => 0,
        };
        let mut all: Vec<EntryExt<'_>> = Vec::with_capacity(hint);
        let mut iter: DirHandleIter<'_> = DirHandleIter::new(self, false).plain();
        all.extend(iter.by_ref());
        let error: Option<Errno> = iter.error();
        let n_dirs: usize = partition_dirs_first(&mut all);
        // names are unique within a directory: the unstable sort is stable here
        all[..n_dirs].sort_unstable();
        all[n_dirs..].sort_unstable();
        DirHandleIterSorted { entries: all.into_iter(), error }
    }
}

/**
Move the directory entries to the front of `entries` (in place, order
within each half not kept) and return how many there are, so that
subdirectories and the rest can be scheduled differently: `entries[..n]`
are the directories, `entries[n..]` everything else. Entries whose type
cannot be determined count as non-directories, as everywhere else. One
`is_dir()` per entry - on a filesystem without `d_type` that is one
`fstatat` each, cached in the entry. What `iter_sorted()` runs before
sorting the two halves.
*/
pub fn partition_dirs_first(entries: &mut [EntryExt<'_>]) -> usize {
    let mut n_dirs: usize = 0;
    for i in 0..entries.len() {
        if entries[i].is_dir() {
            entries.swap(n_dirs, i);
            n_dirs += 1;
        }
    }
    n_dirs
}

/* --------------------------------- */

impl Hash for DirHandle {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.fd.as_raw_fd().hash(state);
    }
}

impl Eq for DirHandle {}

impl PartialEq for DirHandle {
    fn eq(&self, other: &Self) -> bool {
        // two live handles never share an fd, so the number is the identity
        self.fd.as_raw_fd() == other.fd.as_raw_fd()
    }
}

impl AsRawFd for DirHandle {
    /**
    The file descriptor continues to be owned by the [DirHandle], so
    callers must not keep a [RawFd] after the `DirHandle` is dropped.
    */
    fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }
}

impl AsFd for DirHandle {
    /// Borrowed for no longer than the handle lives, unlike [AsRawFd::as_raw_fd].
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

/*
DirHandle is automatically Send and Sync (an owned fd and plain data),
so no `unsafe impl` is needed - and having one would silently mask a
future field that is not. These assertions keep the requirements checked
at compile time: [OpenHandles] moves handles across threads and shares
them, and so needs both.

INVARIANT behind the Sync: every `&self` method works on the fd alone
(fstat / fstatat / openat2 / the `*at` mutators / readlink of procfs)
and none reads or moves its position. A method that lists, or seeks,
must take `&mut self`: the position belongs to the open file
description, and two readers of it would each get part of the directory.
*/
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DirHandle>();
    assert_send_sync::<OpenHandles>();
};

#[cfg(feature = "size_of")]
impl SizeOf for DirHandle {
    /**
    Nothing: a handle is its fd and its [DirectoryState], both inline and
    counted by the caller via `size_of::<DirHandle>()`. The buffer a
    listing reads into belongs to the pass, not to the handle (see
    `DirReader`); up to 0.7.3 a handle carried libc's `DIR` stream, 32 KiB
    to 1 MiB of heap for as long as it was open.
    */
    fn size_of_children(&self, _context: &mut Context) {}
}

/* ######################################################################### */

/**
One record of a `getdents64` buffer, borrowed from it: the kernel's
`struct linux_dirent64` without its `d_off` and `d_reclen`.
*/
#[derive(Debug, Clone, Copy)]
struct DirRecord<'b> {
    /// the name with its trailing NUL, which is its only one
    name: &'b [u8],
    ino: u64,
    /// the kernel's `DT_*` value
    d_type: u8,
}

/**
The reader of one pass over a directory fd: `getdents64` into a buffer,
and a cursor over the records in it. It replaces libc's `DIR` stream and
nix's iterator over that (up to 0.7.3), which cost three more syscalls per
directory (`fdopendir` asks `fstat` and `fcntl` twice), a buffer of
`st_blksize` allocated at every open, and an allocated `CString` per
entry.

- The buffer belongs to the pass, not to the handle: taken at the first
  read, given back when the directory has been read to its end, when the
  read fails, or when the reader drops. It comes from a spare one kept
  per thread ([SPARE_BUF]), so a walker that lists one directory after
  another allocates once per thread.
- The current record is looked at in place (`settle()` / `record()`),
  which is the one-entry lookahead `DirHandleIter` needs to prefer
  directories; nothing is copied until an [EntryExt] is built.
- The first read of a pass rewinds the fd if an earlier pass (or the
  previous owner of the fd) may have moved it: see `DirHandle::moved`.
- A failing read ends the pass and stays in `ended`, so that the error
  is reported for as long as the reader lives and the syscall is not
  issued again (a persistent `ESTALE` or `EIO` would otherwise spin).
*/
#[derive(Debug)]
struct DirReader<'h> {
    fd: BorrowedFd<'h>,
    /// the handle's flag: see `DirHandle::moved`
    moved: &'h mut bool,
    /// the `getdents64` buffer while the pass has unread records, or may get more
    buf: Option<Box<[u8]>>,
    /// offset of the current record in `buf`
    pos: usize,
    /// end of the records in `buf`
    end: usize,
    /// length of the settled record at `pos` and of its name with the NUL; `(0, 0)`: none settled
    cur: (usize, usize),
    /// set once the pass is over: `Some(None)` at the end of the directory,
    /// `Some(Some(errno))` after a failed read
    ended: Option<Option<Errno>>,
    /// pass over `.` and `..` without showing them
    skip_dots: bool,
}

thread_local! {
    /// One spare `getdents64` buffer per thread: see [DirReader].
    static SPARE_BUF: Cell<Option<Box<[u8]>>> = const { Cell::new(None) };
}

impl<'h> DirReader<'h> {
    /// A reader for one pass over `handle`. Nothing is read (or rewound) yet.
    fn new(handle: &'h mut DirHandle, skip_dots: bool) -> Self {
        Self::of(&handle.fd, &mut handle.moved, skip_dots)
    }

    /// `new()` for a caller that borrows the handle's other fields too.
    fn of(fd: &'h OwnedFd, moved: &'h mut bool, skip_dots: bool) -> Self {
        Self {
            fd: fd.as_fd(),
            moved,
            buf: None,
            pos: 0,
            end: 0,
            cur: (0, 0),
            ended: None,
            skip_dots,
        }
    }

    /// The read error that ended this pass, if one did.
    #[inline]
    fn error(&self) -> Option<Errno> {
        self.ended.flatten()
    }

    /// End the pass: at the end of the directory (`None`) or with an error.
    fn end_with(&mut self, error: Option<Errno>) {
        self.ended = Some(error);
        (self.pos, self.end, self.cur) = (0, 0, (0, 0));
        self.release();
    }

    /// Hand the buffer back for the thread's next pass.
    fn release(&mut self) {
        if let Some(buf) = self.buf.take() {
            // (a thread that is shutting down has no slot any more: the buffer just drops)
            let _ = SPARE_BUF.try_with(|spare: &Cell<Option<Box<[u8]>>>| spare.set(Some(buf)));
        }
    }

    /// Read the next batch of records into the buffer, or end the pass.
    #[cold]
    fn fill(&mut self) {
        if self.buf.is_none() {
            // the first read of this pass
            if *self.moved {
                if let Err(errno) = lseek(self.fd, 0, Whence::SeekSet) {
                    return self.end_with(Some(errno));
                }
            }
            *self.moved = true;
            let spare: Option<Box<[u8]>> = SPARE_BUF.try_with(Cell::take).ok().flatten();
            self.buf = Some(spare.unwrap_or_else(|| vec![0; DIR_BUF_SIZE].into_boxed_slice()));
        }
        let buf: &mut [u8] = self.buf.as_deref_mut().expect("set above");
        let read: usize = loop {
            /*
            SAFETY: `buf` is ours and writable for `buf.len()` bytes, the fd
            borrowed for the call. The raw syscall: libc has no wrapper for
            it on musl, and glibc's exists since 2.30 only.
            */
            let rc: libc::c_long = unsafe {
                libc::syscall(libc::SYS_getdents64, self.fd.as_raw_fd(), buf.as_mut_ptr(), buf.len())
            };
            match rc {
                n if n >= 0 => break n as usize,
                _ => match Errno::last() {
                    Errno::EINTR => continue,
                    errno => return self.end_with(Some(errno)),
                },
            }
        };
        match read {
            0 => self.end_with(None),
            n => (self.pos, self.end, self.cur) = (0, n.min(buf.len()), (0, 0)),
        }
    }

    /**
    Settle on the next record to hand out, reading more as needed and
    passing over the dots when asked to: `true` if `record()` has one,
    `false` once the pass is over (see `error()` for how it ended). The
    record stays the current one until `advance()`.

    Every record is checked against the bytes that were read before it
    is trusted - its length, and that its name ends within it - so the
    rest of the code slices without `unsafe`; a record that fails the
    check (no kernel filesystem makes one; a FUSE server could) ends the
    pass with `EIO`.
    */
    #[inline]
    fn settle(&mut self) -> bool {
        loop {
            if self.cur.0 != 0 {
                return true;
            }
            if self.pos >= self.end {
                if self.ended.is_some() {
                    return false;
                }
                self.fill();
                continue;
            }
            let Some(buf) = self.buf.as_deref() else { return false };
            let rest: &[u8] = &buf[self.pos..self.end];
            let reclen: usize = match rest.get(16..18) {
                Some(len) => usize::from(u16::from_ne_bytes([len[0], len[1]])),
                None => 0,
            };
            let name_len: Option<usize> = match rest.get(..reclen) {
                Some(record) if reclen > DIRENT_NAME_AT => record_name_len(record),
                _ => None,
            };
            let Some(name_len) = name_len else {
                self.end_with(Some(Errno::EIO));
                return false;
            };
            if self.skip_dots && matches!(&rest[DIRENT_NAME_AT..DIRENT_NAME_AT + name_len], DOT1 | DOT2) {
                self.pos += reclen;
                continue;
            }
            self.cur = (reclen, name_len + 1);
            return true;
        }
    }

    /// The record `settle()` settled on. Must follow a `settle()` that returned `true`.
    #[inline]
    fn record(&self) -> DirRecord<'_> {
        debug_assert!(self.cur.0 != 0, "record() without a settled record");
        let buf: &[u8] = self.buf.as_deref().unwrap_or_default();
        let rec: &[u8] = &buf[self.pos..self.pos + self.cur.0];
        DirRecord {
            name: &rec[DIRENT_NAME_AT..DIRENT_NAME_AT + self.cur.1],
            ino: u64::from_ne_bytes(rec[..8].try_into().expect("8 bytes")),
            d_type: rec[18],
        }
    }

    /// Step past the settled record.
    #[inline]
    fn advance(&mut self) {
        self.pos += self.cur.0;
        self.cur = (0, 0);
    }

    /// The next record as an [EntryExt], or `None` once the pass is over.
    #[inline]
    fn next_entry(&mut self) -> Option<EntryExt<'h>> {
        if !self.settle() {
            return None;
        }
        let entry: EntryExt<'h> = EntryExt::from_record(&self.record(), self.fd);
        self.advance();
        Some(entry)
    }
}

impl Drop for DirReader<'_> {
    fn drop(&mut self) {
        self.release();
    }
}

/**
Length of the name in a directory record (all of it, longer than the
header before the name): the offset of the first NUL from `d_name` on,
`None` if there is none. This runs once per entry listed, so it looks
at eight bytes at a time: a record is a multiple of eight bytes long
with its name at offset 19, so the words from offset 16 on cover the
name exactly once the three header bytes in the first of them
(`d_reclen`, `d_type`) are masked out. A word holds a zero byte where
`(w - 0x01..01) & !w & 0x80..80` is not zero, and the lowest bit set in
that is in the first such byte. A record of another length (which the
kernel does not make) has its last bytes looked at one by one.
*/
#[inline]
fn record_name_len(record: &[u8]) -> Option<usize> {
    const LOW: u64 = 0x0101_0101_0101_0101;
    const HIGH: u64 = 0x8080_8080_8080_8080;
    // the bytes at 16, 17 and 18 of a little-endian word
    const HEADER: u64 = 0x00ff_ffff;
    let mut at: usize = 16;
    let (words, tail): (&[[u8; 8]], &[u8]) = record[at..].as_chunks::<8>();
    for word in words {
        let mut w: u64 = u64::from_le_bytes(*word);
        if at == 16 {
            w |= HEADER;
        }
        let zeros: u64 = w.wrapping_sub(LOW) & !w & HIGH;
        if zeros != 0 {
            return Some(at + (zeros.trailing_zeros() / 8) as usize - DIRENT_NAME_AT);
        }
        at += 8;
    }
    (at.max(DIRENT_NAME_AT)..at + tail.len())
        .find(|i: &usize| record[*i] == 0)
        .map(|i: usize| i - DIRENT_NAME_AT)
}

/// The `d_type` of a directory record as nix's [Type]; `None` for
/// `DT_UNKNOWN` (and for a value the kernel does not define).
#[inline]
fn d_type_of(d_type: u8) -> Option<Type> {
    match d_type {
        libc::DT_FIFO => Some(Type::Fifo),
        libc::DT_CHR => Some(Type::CharacterDevice),
        libc::DT_DIR => Some(Type::Directory),
        libc::DT_BLK => Some(Type::BlockDevice),
        libc::DT_REG => Some(Type::File),
        libc::DT_LNK => Some(Type::Symlink),
        libc::DT_SOCK => Some(Type::Socket),
        _ => None,
    }
}

/**
The return type of [DirHandle::raw_iter]: every record of the directory
as an [EntryExt], `.` and `..` included. A read error is yielded once,
as the last item.
*/
#[derive(Debug)]
pub struct DirRawIter<'handle> {
    inner: DirReader<'handle>,
    /// the error has been yielded
    reported: bool,
}

impl<'handle> Iterator for DirRawIter<'handle> {
    type Item = Result<EntryExt<'handle>, Errno>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(entry) = self.inner.next_entry() {
            return Some(Ok(entry));
        }
        match self.inner.error() {
            Some(errno) if !self.reported => {
                self.reported = true;
                Some(Err(errno))
            }
            _ => None,
        }
    }
}

impl FusedIterator for DirRawIter<'_> {}

/* ######################################################################### */

/**
A wrapper around [std::collections::VecDeque] that provides additional
methods for handling different types, in this case [[EntryExt]] structs.
*/
#[derive(Debug)]
struct BufDeque<T> {
    q: VecDeque<T>,
    /**
    Number of directory entries currently buffered. Lets `try_pop_dir`
    skip the linear scan in the (common) all-files case. The counter
    stays in sync because `is_dir()` is stable per entry - `d_type` is
    fixed and the stat fallback result is cached - and all mutation
    goes through `push` / `try_pop_dir` (no `DerefMut` escape hatch).
    */
    n_dirs: usize,
}

impl<'h> BufDeque<EntryExt<'h>> {
    /**
    An empty buffer that owns no heap yet: every [DirHandleIter] carries
    one, but the plain-mode passes (`entries()`, `directory_state()`,
    `iter_untracked()`) never fill it, so the 64-entry (5 KiB) allocation
    is deferred to the first `reserve()`, which only `fill_buffer` calls.
    */
    pub fn new() -> Self {
        Self {
            q: VecDeque::new(),
            n_dirs: 0,
        }
    }

    /// Make room for `n` entries beyond the current length (no-op once
    /// the buffer has its capacity).
    #[inline]
    pub fn reserve(&mut self, n: usize) {
        self.q.reserve(n);
    }

    /// Push an entry to the buffer. Directories to the front, rest to back.
    pub fn push(&mut self, entry: EntryExt<'h>) {
        if entry.is_dir() {
            self.q.push_front(entry);
            self.n_dirs += 1;
        } else {
            self.q.push_back(entry);
        }
    }

    /// Any directory entries in the buffer?
    #[expect(dead_code)]
    pub fn has_dir(&self) -> bool {
        self.n_dirs > 0
    }

    /**
    Pop the next entry, preferring directories. Since `push` is the only
    way in and it puts directories at the front and everything else at the
    back, the buffered directories always form a prefix of the queue - so
    "the first directory" is simply the front entry whenever `n_dirs > 0`,
    and no scan is needed. With no directories buffered, the oldest entry
    is popped instead.

    The returned flag says whether the popped entry is a directory, so the
    caller does not have to re-derive it via `is_dir()`.
    */
    pub fn try_pop_dir(&mut self) -> Option<(EntryExt<'h>, bool)> {
        let entry: EntryExt<'h> = self.q.pop_front()?;
        if self.n_dirs > 0 {
            debug_assert!(entry.is_dir(), "n_dirs > 0 but the front entry is not a directory");
            self.n_dirs -= 1;
            return Some((entry, true));
        }
        Some((entry, false))
    }
}

/* --------------------------------- */

impl<'h> Default for BufDeque<EntryExt<'h>> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Deref for BufDeque<T> {
    type Target = VecDeque<T>;

    fn deref(&self) -> &Self::Target {
        &self.q
    }
}

/* ######################################################################### */

/// The return type of [DirHandle::iter]
#[derive(Debug)]
pub struct DirHandleIter<'handle> {
    inner: DirReader<'handle>,
    buf: BufDeque<EntryExt<'handle>>,
    state: &'handle mut DirectoryState,
    stat: bool,
    /// shall we finalize the [DirectoryState] when the pass completes?
    update: bool,
    /**
    Plain mode: a straight pass over the stream without the dir-first
    lookahead buffer. Used by `entries()` / `directory_state()`, which
    partition or hash everything afterwards and gain nothing from the
    ordering heuristic. State tracking works exactly as in buffered mode.
    */
    plain: bool,
    /// running digest fold of dir entries - used for state hashing
    dirs: DigestFold,
    /// running digest fold of file entries - used for state hashing
    files: DigestFold,
    /**
    When this pass started (before the first `readdir`). Becomes the
    `when` of the finalized [DirectoryState] - see `state_changed_fast()`
    for why the start, and not the end, of the pass is the right stamp.
    */
    started: TimeSinceEpoch,
    /// the directory's own timestamps, taken just before `started` when
    /// this pass is to finalize the [DirectoryState]
    stamp: Option<DirStamp>,
}

impl<'handle> DirHandleIter<'handle> {
    pub fn new(handle: &'handle mut DirHandle, stat: bool) -> Self {
        // lazy one-shot state population: only the first complete pass
        // over a handle computes the DirectoryState
        let update: bool = handle.state.when.is_none();
        Self::with_update(handle, stat, update)
    }

    /// Like `new()`, but with explicit control over whether this pass
    /// finalizes the [DirectoryState] of the parent handle.
    fn with_update(handle: &'handle mut DirHandle, stat: bool, update: bool) -> Self {
        // only a finalizing pass needs the stamp (one fstat)
        let stamp: Option<DirStamp> = if update { DirStamp::of(&handle.fd) } else { None };
        Self {
            inner: DirReader::of(&handle.fd, &mut handle.moved, true),
            buf: BufDeque::default(),
            state: &mut handle.state,
            stat,
            update,
            plain: false,
            dirs: DigestFold::default(),
            files: DigestFold::default(),
            started: TimeSinceEpoch::new(),
            stamp,
        }
    }

    /// Switch this iterator to plain mode (see the `plain` field).
    fn plain(mut self) -> Self {
        self.plain = true;
        self
    }

    /// Is the pass over? A read error ends it too, and stays (see [DirReader]).
    #[inline]
    fn done(&mut self) -> bool {
        !self.inner.settle()
    }

    /**
    The `readdir` (`getdents64`) error that ended this pass early, if
    any. Answers from what the pass has seen and reads nothing itself:
    ask once the iterator has returned `None`.
    */
    pub fn error(&mut self) -> Option<Errno> {
        self.inner.error()
    }

    /// Did the pass stop early due to a read error?
    #[inline]
    fn errored(&mut self) -> bool {
        self.error().is_some()
    }

    /**
    Look at the next record to see whether it is a directory, without
    taking it. `None` when the filesystem does not say (`d_type` is
    `DT_UNKNOWN`): the entry has to be taken and stat()ed to know. The
    reader has passed over `.` and `..` by then, so they are never taken
    for "a directory comes next".
    */
    fn is_next_dir(&mut self) -> Option<bool> {
        if !self.inner.settle() {
            return Some(false);
        }
        match self.inner.record().d_type {
            libc::DT_UNKNOWN => None,
            d_type => Some(d_type == libc::DT_DIR),
        }
    }

    /**
    The inner iterator is exhausted or has hit a sticky error: finalize
    the [DirectoryState] if this pass was clean, complete and asked for
    it. Safe to call repeatedly; only the first call after a clean pass
    does any work.
    */
    fn finish(&mut self) {
        debug!(target: "DirHandleIter::next", "iter_done: {:?}", self.inner);
        if self.errored() {
            /*
            the listing is incomplete, so we must not finalize the
            DirectoryState from partial data; `when` stays as-is and
            a later full pass will compute the state instead.
            */
            warn!(target: "DirHandleIter::next",
                "readdir error ended iteration early (listing incomplete): {:?}",
                self.inner.error());
            return;
        }
        if self.update {
            self.update = false;
            *self.state =
                DirectoryState::from_pass(&self.dirs, &self.files, self.started, self.stamp);
            trace!(target: "DirHandle.state", "{:?}", self.state);
        }
    }

    /// Get one entry from the inner iterator.
    fn get_one(&mut self) -> Option<EntryExt<'handle>> {
        let Some(entry) = self.inner.next_entry() else {
            if let Some(e) = self.inner.error() {
                trace!(target: "readdir_err", "readdir failed, ending iteration: {e}");
            }
            return None;
        };
        if self.stat {
            entry.stat();
        }
        trace!(target: "name", "{:?} : {:?}", entry.name(), entry);
        if self.update {
            // fold the entry's stable digest into the running state hash
            let digest: u64 = entry.xxh3_digest();

            #[cfg(debug_assertions)]
            debug!(target: "get_one", "{:?} : ino {} : xxh3_digest: 0x{digest:x}",
                entry.name(), entry.ino());

            match entry.file_type() {
                Some(Type::Directory) => self.dirs.push(digest),
                // files, special files and unknown types all count as files
                _ => self.files.push(digest),
            }
        }
        Some(entry)
    }

    /// Fill the lookahead buffer with entries.
    #[instrument(level = "trace", skip_all)]
    fn fill_buffer(&mut self) {
        // only called on an empty buffer: allocates the first time, then a no-op
        self.buf.reserve(LOOKAHEAD_BUFFER_SIZE);
        while self.buf.len() < LOOKAHEAD_BUFFER_SIZE {
            if let Some(entry) = self.get_one() {
                self.buf.push(entry);
            } else {
                trace!(target: "iter_empty", "{:?}", self.inner);
                break;
            }
        }
    }
}

impl<'handle> Iterator for DirHandleIter<'handle> {
    type Item = EntryExt<'handle>;

    /// The buffered entries are certain to be yielded; what the stream
    /// still holds is unknown.
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.buf.len(), None)
    }

    fn next(&mut self) -> Option<Self::Item> {
        if self.plain {
            // straight pass: no lookahead, no reordering
            return match self.get_one() {
                Some(entry) => Some(entry),
                None => {
                    self.finish();
                    None
                }
            };
        }
        loop {
            if let Some((entry, is_dir)) = self.buf.try_pop_dir() {
                if is_dir {
                    return Some(entry);
                } else {
                    match self.done() {
                        true => return Some(entry),
                        false => {
                            // give it another chance to return a directory entry,
                            // since all we have in the buffer are not directories
                            if let Some(is_dir) = self.is_next_dir() {
                                // entry type is known in `dirent.d_type`
                                if is_dir {
                                    self.buf.push(entry);
                                    return self.get_one();
                                } else {
                                    return Some(entry);
                                }
                            } else {
                                // we must get the next entry to determine its type
                                match self.get_one() {
                                    Some(extra) => {
                                        trace!(target: "try_get_extra_dir", "{:?} : {extra:?}", extra.name());
                                        if extra.is_dir() {
                                            // push the current entry back to the buffer...
                                            self.buf.push(entry);
                                            // ... and return the directory entry
                                            return Some(extra);
                                        } else {
                                            self.buf.push(extra);
                                            return Some(entry);
                                        }
                                    }
                                    None => {
                                        // inner iterator exhausted; the current
                                        // entry is the last one to yield.
                                        return Some(entry);
                                    }
                                }
                            }
                        }
                    }
                }
            } else if self.done() {
                self.finish();
                return None;
            } else if self.buf.is_empty() {
                self.fill_buffer();
            }
        }
    }
}

/* ######################################################################### */

/**
A sorted iterator over the entries in a directory.

The `'handle` lifetime comes from the entries themselves (each holds a
`BorrowedFd<'handle>` of the parent [DirHandle]), so the vec cannot
outlive the handle - no extra marker needed.

A plain [vec::IntoIter] rather than an [EntryVec]: [EnhVec] has its own
`Drop`, which (without the unstable `#[may_dangle]` that [Vec] uses) keeps
the handle borrowed until the iterator goes out of scope, even when it is
no longer used.
*/
#[derive(Debug)]
pub struct DirHandleIterSorted<'handle> {
    entries: vec::IntoIter<EntryExt<'handle>>,
    /// the `readdir` error that cut the listing short, if one did
    error: Option<Errno>,
}

impl DirHandleIterSorted<'_> {
    /**
    The `readdir` error that ended the listing early, if any: the
    entries this iterator yields are then only those read before it.
    Known from the start, as the directory is read in `iter_sorted()`.
    */
    pub fn error(&self) -> Option<Errno> {
        self.error
    }
}

impl<'handle> Iterator for DirHandleIterSorted<'handle> {
    type Item = EntryExt<'handle>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.entries.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.entries.size_hint()
    }
}

impl<'handle> DoubleEndedIterator for DirHandleIterSorted<'handle> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.entries.next_back()
    }
}

impl ExactSizeIterator for DirHandleIterSorted<'_> {}

impl FusedIterator for DirHandleIterSorted<'_> {}

/**
Once a pass has ended, `next()` keeps answering `None` without touching
the fd: the buffer is empty and `done()` is answered by the end (or the
error) the `DirReader` has recorded.
*/
impl FusedIterator for DirHandleIter<'_> {}

/* ######################################################################### */

/**
A container for open directory handles ([DirHandle]s).

Thread-safe due to the inner [DashMap] being thread-safe.

**NOTE**: trying to check out more than 1 handle at a time from the same thread
(aka. holding more than one reference into `OpenHandles`) may lead to a deadlock
due to the internal locking of `DashMap`. You have been warned.
*/
#[derive(Default, Debug)]
pub struct OpenHandles(DashMap<RawFd, DirHandle>);

impl OpenHandles {
    pub fn new() -> Self {
        Self(DashMap::new())
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether we have such file descriptor.
    pub fn contains(&self, fd: RawFd) -> bool {
        self.0.contains_key(&fd)
    }
    /// Whether we have such handle. Slower than `contains(fd)`.
    pub fn contains_handle(&self, handle: &DirHandle) -> bool {
        self.0.iter().any(|entry| entry.value() == handle)
    }

    /**
    Check out a handle from the map. Only allows one borrow at a time due
    to internally using [DashMap::get_mut], which returns a [RefMut].
    This is also thread-safe as DashMap (RefMut) is thread-safe due to its
    internal locking using [parking_lot::RwLock].
    */
    fn checkout<'a>(&'a self, fd: RawFd) -> Option<CheckedOutHandle<'a>> {
        Some(self.wrap(self.0.get_mut(&fd)?))
    }

    /// Wrap an already write-locked map entry into a [CheckedOutHandle].
    fn wrap<'a>(&'a self, ref_handle: RefMut<'a, RawFd, DirHandle>) -> CheckedOutHandle<'a> {
        CheckedOutHandle {
            inner: ref_handle,
            pool: self,
            _not_send: PhantomData,
        }
    }

    /**
    Open a directory, insert its handle into the map and return it.

    **NOTE**: may deadlock if called while holding any kind of reference
    into this [OpenHandles] in the same thread.
    */
    pub fn open<P: AsRef<Path>>(&'_ self, path: P) -> io::Result<CheckedOutHandle<'_>> {
        Ok(self.adopt(DirHandle::new(path)?))
    }

    /**
    Insert a handle opened elsewhere (e.g. [DirHandle::open_beneath]) and
    return it checked out, in one step like [OpenHandles::open].

    **NOTE**: may deadlock if called while holding any kind of reference
    into this [OpenHandles] in the same thread.
    */
    pub fn adopt(&'_ self, handle: DirHandle) -> CheckedOutHandle<'_> {
        let fd: RawFd = handle.as_raw_fd();
        /*
        `entry().insert()` inserts the handle and hands back the write-locked
        `RefMut` in one step under the shard lock, so there is no window in
        which another thread could `close(fd)` our freshly opened handle
        between the insert and the checkout (which the previous
        insert-then-get_mut sequence had to report as an io::Error).
        */
        self.wrap(self.0.entry(fd).insert(handle))
    }

    /// Insert a handle into the map. Replaces an existing handle with the same
    /// file descriptor, if present.
    pub fn insert(&self, handle: DirHandle) {
        self.0.insert(handle.as_raw_fd(), handle);
    }

    /**
    Get a [DirHandle] if we have it.

    **NOTE**: may deadlock if called while holding any kind of reference
    into this [OpenHandles] in the same thread.
    */
    pub fn get(&'_ self, fd: RawFd) -> Option<CheckedOutHandle<'_>> {
        self.checkout(fd)
    }

    /// Remove a handle from the map and hand it back to the caller (the
    /// directory stays open - dropping the returned handle closes it).
    pub fn remove(&self, fd: RawFd) -> Option<DirHandle> {
        self.0.remove(&fd).map(|(_, handle)| handle)
    }

    /// Close an open directory handle and release its file descriptor.
    pub fn close(&self, fd: RawFd) {
        self.0.remove(&fd);
    }

    /// Close all open directory handles (and release their file descriptors).
    pub fn close_all(&self) {
        self.0.clear();
    }

    /**
    Run a closure on each [DirHandle] in random order.

    **NOTE**: may deadlock if called while holding a mutable reference
    into this [OpenHandles] in the same thread.
    */
    pub fn for_each<F>(&self, mut f: F)
    where
        F: FnMut(&DirHandle),
    {
        self.0.iter().for_each(|item| {
            f(item.value());
        });
    }

    /**
    Run a mutating closure on each [DirHandle] in random order.

    **NOTE**: may deadlock if called while holding any kind of reference
    into this [OpenHandles] in the same thread.
    */
    pub fn for_each_mut<F>(&self, mut f: F)
    where
        F: FnMut(&mut DirHandle),
    {
        self.0.iter_mut().for_each(|mut item| {
            f(item.value_mut());
        });
    }
}

/*
OpenHandles is Send and Sync by itself now that DirHandle is (asserted
next to DirHandle, with the invariant that keeps it true). Up to 0.7.3 a
handle held libc's `DIR*`, which is not Sync, and this was an
`unsafe impl Sync` resting on the same invariant.
*/

#[cfg(feature = "size_of")]
impl SizeOf for OpenHandles {
    fn size_of_children(&self, context: &mut Context) {
        if self.0.capacity() > 0 {
            /*
            DashMap keeps `(key, value)` pairs inline in its hashbrown
            tables, so the slot size is that tuple's size. A handle has no
            heap children of its own (see its `SizeOf`); the recursion
            below stays for when it gets some.
            */
            let slot: usize = std::mem::size_of::<(RawFd, DirHandle)>();
            let used: usize = slot * self.0.len();
            let total: usize = slot * self.0.capacity();
            context
                .add(used)
                .add_excess(total - used)
                .add_distinct_allocation();

            self.0.iter().for_each(|itm| {
                itm.value().size_of_children(context);
            });
        }

        self.0.hasher().size_of_children(context);
    }
}

/**
An exclusively locked [DirHandle] from the [OpenHandles] container.

`CheckedOutHandle` implements [Deref] and [DerefMut] so you can use it
as a `DirHandle` directly. In addition, it has a `close()` method which
removes the `DirHandle` from parent `OpenHandles` (hence the directory
handle is closed and its file descriptor released when dropped).

A checked-out handle is an active DashMap shard lock and must stay on
the thread that took it, so the type is deliberately `!Send`:

```compile_fail
use dirhandle::OpenHandles;
fn assert_send<T: Send>(_: &T) {}
let pool = OpenHandles::new();
let h = pool.open(std::path::Path::new("/")).unwrap();
assert_send(&h); // error: `Rc<()>` cannot be sent between threads safely
```
*/
pub struct CheckedOutHandle<'a> {
    inner: RefMut<'a, RawFd, DirHandle>,
    /// the pool this handle was checked out from - `close()` removes it there
    pool: &'a OpenHandles,
    /*
    Marker that makes the type `!Send` (and `!Sync`). Earlier versions got
    the same effect from an `Rc<dyn Fn(RawFd)>` close callback, which cost
    a heap allocation and a vtable call per checkout; a zero-sized `Rc`
    phantom keeps the property for free. Do not "fix" this to `Arc` or
    remove it - moving a live lock guard across threads violates DashMap's
    locking model (see doc/design/open-handles.md).
    */
    _not_send: PhantomData<Rc<()>>,
}

impl<'a> CheckedOutHandle<'a> {
    /**
    Close this [DirHandle] and release its file descriptor.

    NOTE: the internal lock must be released before removing the entry
    (see the deadlock caveat on [OpenHandles]), which opens a tiny
    window where another thread may close this fd and the kernel may
    recycle the number for a freshly opened handle - in that case the
    new entry gets evicted instead. Same fd-reuse caveat as documented
    on `OpenHandles::open`.
    */
    pub fn close(self) {
        let fd: RawFd = *self.inner.key();
        let pool: &'a OpenHandles = self.pool;
        drop(self.inner); // explicitly release the RefMut before touching the map
        pool.close(fd);
    }
}

impl<'a> Deref for CheckedOutHandle<'a> {
    type Target = DirHandle;

    fn deref(&self) -> &Self::Target {
        self.inner.value()
    }
}

impl<'a> DerefMut for CheckedOutHandle<'a> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.inner.value_mut()
    }
}

impl Debug for CheckedOutHandle<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "CheckedOutHandle({:?})", self.inner)
    }
}

/* ########################### UTILITY FUNCTIONS ########################### */

/**
Resolve an open directory file descriptor to its path via
`/proc/self/fd/<fd>`.

NOTE: `/proc/self/fd` is itself a directory (its *entries* are symlinks),
so probing procfs availability must not `readlink()` the directory - that
fails with EINVAL even when procfs is mounted. We attempt the per-fd
resolution directly and only diagnose a missing procfs after a failure.

A directory that has been deleted while we hold it open still resolves
in procfs, to `"<old path> (deleted)"` - a path that does not exist and
that a caller would happily join entry names onto. We detect that case
by link count instead of by string: `rmdir` drops the inode's `st_nlink`
to 0, which `fstat` on the open fd reports, whereas a directory that is
merely *named* `"foo (deleted)"` keeps its links. Deleted directories
therefore fail with `NotFound`.

Takes the bare number so that [DirFd::path] can use it without a
[BorrowedFd] it could not vouch for; a stale number fails at the
`readlink` or describes whatever reused the fd, never worse.
*/
fn proc_fd_path(raw: RawFd) -> io::Result<PathBuf> {
    let link: PathBuf = read_link(format!("{}/{}", PROC_FD_PATH, raw)).map_err(|e| {
        if e.kind() == io::ErrorKind::NotFound && !Path::new(PROC_FD_PATH).is_dir() {
            io::Error::new(io::ErrorKind::Unsupported, "procfs not available")
        } else {
            e
        }
    })?;
    if statx_raw(raw, c"", libc::AT_EMPTY_PATH, libc::STATX_NLINK)?.stx_nlink == 0 {
        return Err(io::Error::new(io::ErrorKind::NotFound, "directory has been deleted"));
    }
    Ok(link)
}

/**
Convert a `(secs, nsecs)` timestamp pair from a [libc::stat] into a
[TimeSinceEpoch]. Inherently lossy: `f64` seconds carry roughly
microsecond precision in the current era, not nanoseconds.
*/
fn stat_time(secs: i64, nsecs: i64) -> TimeSinceEpoch {
    TimeSinceEpoch::new_from(secs as f64 + nsecs as f64 * 1e-9)
}

/// Open a directory and return its handle.
fn get_dir_handle(path: &Path) -> io::Result<OwnedFd> {
    /*
    - O_DIRECTORY: fail with ENOTDIR up front instead of e.g. blocking
      forever on a FIFO.
    - O_CLOEXEC: don't leak directory fds to exec'd children.
    - O_NONBLOCK: belt-and-suspenders against blocking opens (matches
      what std::fs::ReadDir passes to open(2)).
    */
    let flags: OFlag =
        OFlag::O_RDONLY | OFlag::O_DIRECTORY | OFlag::O_CLOEXEC | OFlag::O_NONBLOCK;
    Ok(open(path, flags, Mode::empty())?)
}

/**
`openat2` of `path` relative to `dirfd`. `O_CLOEXEC` is always added so
the fd does not leak across `exec`.

With `RESOLVE_BENEATH` the kernel answers `EAGAIN` when a `..` is walked
(in `path`, or in the target of a symlink on the way) while a rename or
a mount happens anywhere on the system, as it cannot tell then whether
the walk stayed beneath `dirfd`: nothing is wrong with the entry, and
openat2(2) leaves the retry to the caller. So the open is tried again,
[OPEN_RETRIES] times at most - under a steady stream of renames one
attempt in twenty fails, which that many in a row do not.
*/
fn openat_how<Fd: AsFd, P: ?Sized + NixPath>(
    dirfd: Fd,
    path: &P,
    flags: OFlag,
    resolve: ResolveFlag,
) -> io::Result<OwnedFd> {
    let open_how: OpenHow = OpenHow::new().flags(flags | OFlag::O_CLOEXEC).resolve(resolve);
    let dirfd: BorrowedFd<'_> = dirfd.as_fd();
    let mut tries: usize = 0;
    loop {
        match openat2(dirfd, path, open_how) {
            Err(Errno::EAGAIN) if tries < OPEN_RETRIES => tries += 1,
            res => return Ok(res?),
        }
    }
}

/**
A new `O_PATH` fd of the directory `name` in the directory `dirfd` (`.`
for `dirfd` itself), opened like [DirHandle::open_at]: never through a
symlink (`ENOTDIR` for one in the last component, `ELOOP` in another),
nothing above `dirfd` reachable. Something to open entries relative to
([DirHandle::open_at], [read_nofollow_at], ...) and to `fstat`, that
outlives whatever `dirfd` belongs to: a new open file description that
shares nothing with a handle's directory stream, and cannot be listed.

Takes any directory fd, so also one borrowed from a handle whose entries
still borrow the handle itself.
*/
pub fn path_fd_at<Fd: AsFd, P: ?Sized + NixPath>(dirfd: Fd, name: &P) -> io::Result<OwnedFd> {
    openat_how(dirfd, name, PATH_FD_FLAGS.union(OFlag::O_NOFOLLOW), RESOLVE_NO_LINKS)
}

/**
An `O_PATH` fd of the directory at `path`, symlinks in it followed: the
way in for a root the caller names and trusts, where [path_fd_at] and
[path_fd_beneath] are for what lies below one. Needs no read permission
on the directory. `ENOTDIR` for anything but a directory.
*/
pub fn path_fd_of<P: ?Sized + NixPath>(path: &P) -> io::Result<OwnedFd> {
    Ok(open(path, PATH_FD_FLAGS.union(OFlag::O_CLOEXEC), Mode::empty())?)
}

/**
A new `O_PATH` fd of the directory at `rel` below the directory `dirfd`,
resolved like [DirHandle::open_beneath] (no symlink in any component,
chunks past `PATH_MAX`, `InvalidInput` for an absolute `rel` or a `..`)
and opened like [path_fd_at]. Unlike a [DirHandle], it needs no read
permission on the directory, only search permission on the way to it.
*/
pub fn path_fd_beneath<Fd: AsFd>(dirfd: Fd, rel: &Path) -> io::Result<OwnedFd> {
    let (held, last): (Option<OwnedFd>, Vec<u8>) = resolve_beneath(dirfd.as_fd(), rel)?;
    let at: BorrowedFd = held.as_ref().map_or(dirfd.as_fd(), |fd: &OwnedFd| fd.as_fd());
    path_fd_at(at, last.as_slice())
}

/**
Resolve all of `rel` below `dirfd` but its last chunk (see
[DirHandle::open_beneath]): returns the `O_PATH` fd that chunk is to be
opened from, if any chunk came before it ([None]: from `dirfd` itself),
and the chunk, `.` for an empty `rel`.
*/
fn resolve_beneath(dirfd: BorrowedFd<'_>, rel: &Path) -> io::Result<(Option<OwnedFd>, Vec<u8>)> {
    if rel.is_absolute() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "absolute path"));
    }
    let mut held: Option<OwnedFd> = None;
    let mut chunk: Vec<u8> = Vec::new();
    for part in rel.as_os_str().as_bytes().split(|b: &u8| *b == b'/') {
        match part {
            b"" | DOT1 => continue,
            DOT2 => return Err(io::Error::new(io::ErrorKind::InvalidInput, "`..` component")),
            _ => {}
        }
        // the chunk is full: resolve it, and continue from there
        if !chunk.is_empty() && chunk.len() + 1 + part.len() > PATH_CHUNK_MAX {
            let at: BorrowedFd = held.as_ref().map_or(dirfd, |fd: &OwnedFd| fd.as_fd());
            held = Some(openat_how(at, chunk.as_slice(), PATH_FD_FLAGS, RESOLVE_NO_LINKS)?);
            chunk.clear();
        }
        if !chunk.is_empty() {
            chunk.push(b'/');
        }
        chunk.extend_from_slice(part);
    }
    if chunk.is_empty() {
        chunk.extend_from_slice(DOT1);
    }
    Ok((held, chunk))
}

/**
Open `name` in the directory `dirfd` for reading, never through a
symlink: a symlink as the entry itself fails with `ELOOP`, and so does
one in any component should `name` hold several. `O_NONBLOCK` keeps a
FIFO from blocking the open (reads of regular files are unaffected).
Nothing above `dirfd` is reachable (`RESOLVE_BENEATH`).

The fd-relative counterpart of opening a full path with `O_NOFOLLOW`,
without its path resolution, its `PATH_MAX` limit, or a symlink swapped
into a parent component redirecting it. Whatever was opened may still
be a FIFO or a device; [open_regular_at] also checks that.
*/
pub fn read_nofollow_at<Fd: AsFd, P: ?Sized + NixPath>(dirfd: Fd, name: &P) -> io::Result<File> {
    openat_how(dirfd, name, READ_NOFOLLOW_FLAGS, RESOLVE_NO_LINKS).map(File::from)
}

/**
[read_nofollow_at], then one `fstat` of the opened file: only a regular
file is returned, anything else (a FIFO, a device, a socket - e.g. a
file replaced since it was listed) fails with `InvalidInput`.

Returns the stat of what was opened, which is what a read of it should
trust: a stat taken when the entry was listed may be older than the
file's last write. The inode is not compared with the listing's
`d_ino`, as the two legitimately differ for a bind-mounted file (and on
some overlay filesystems); a caller that cares can compare `st_ino`.
*/
pub fn open_regular_at<Fd: AsFd, P: ?Sized + NixPath>(
    dirfd: Fd,
    name: &P,
) -> io::Result<(File, libc::stat)> {
    let file: File = read_nofollow_at(dirfd, name)?;
    let st: libc::stat = fstat(&file)?;
    if !EntryType(st.st_mode).is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "not a regular file"));
    }
    Ok((file, st))
}

/**
[read_nofollow_at], then one `statx` of the opened file: as
[open_regular_at], for a caller that wants what `stat` does not carry
(the birth time, say) without a second syscall. `STATX_TYPE` is always
asked for, as the check needs it; see [fstatx] for `mask`.
*/
pub fn open_regular_statx_at<Fd: AsFd, P: ?Sized + NixPath>(
    dirfd: Fd,
    name: &P,
    mask: u32,
) -> io::Result<(File, libc::statx)> {
    let file: File = read_nofollow_at(dirfd, name)?;
    let st: libc::statx = fstatx(&file, mask | libc::STATX_TYPE)?;
    if !EntryType(libc::mode_t::from(st.stx_mode)).is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "not a regular file"));
    }
    Ok((file, st))
}

/**
Run `f` on `name` as a C string once it is a single entry name, as a
listing yields one - not a path: `.`, `..`, an empty name and a name
with a `/` in it fail with `InvalidInput`. The operations that take an
entry name (`DirHandle::lookup()`, the mutators below) go through this,
so that no component but the entry itself is ever resolved: no symlink
in a parent component can redirect them, and nothing above the
directory fd is reachable. (A symlink as the entry itself is operated
on, never followed, by every one of these syscalls.)
*/
fn with_entry_name<P: ?Sized + NixPath, T>(
    name: &P,
    f: impl FnOnce(&CStr) -> io::Result<T>,
) -> io::Result<T> {
    name.with_nix_path(|name: &CStr| {
        if matches!(name.to_bytes(), b"" | DOT1 | DOT2) || name.to_bytes().contains(&b'/') {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "not an entry name"));
        }
        f(name)
    })?
}

/**
Create the directory `name` in the directory `dirfd` (`mkdirat`; `mode`
is masked by the process umask). `name` is a single entry name, not a
path (see [DirHandle::lookup]), so the parent is `dirfd` and nothing
else. `AlreadyExists` if there is an entry of that name, a symlink
included.
*/
pub fn mkdir_at<Fd: AsFd, P: ?Sized + NixPath>(dirfd: Fd, name: &P, mode: Mode) -> io::Result<()> {
    with_entry_name(name, |name: &CStr| Ok(mkdirat(dirfd, name, mode)?))
}

/**
Remove the entry `name` of the directory `dirfd` if it is not a
directory (`unlinkat`): the entry itself, so a symlink is removed, never
its target, and a file with other links stays reachable through those.
`EISDIR` for a directory - [rmdir_at] removes an empty one. `name` is a
single entry name, not a path.
*/
pub fn unlink_at<Fd: AsFd, P: ?Sized + NixPath>(dirfd: Fd, name: &P) -> io::Result<()> {
    with_entry_name(name, |name: &CStr| Ok(unlinkat(dirfd, name, UnlinkatFlags::NoRemoveDir)?))
}

/**
Remove the directory `name` of the directory `dirfd` (`unlinkat` with
`AT_REMOVEDIR`): `ENOTDIR` for anything else (a symlink to a directory
included), `ENOTEMPTY` for a directory with entries. `name` is a single
entry name, not a path.
*/
pub fn rmdir_at<Fd: AsFd, P: ?Sized + NixPath>(dirfd: Fd, name: &P) -> io::Result<()> {
    with_entry_name(name, |name: &CStr| Ok(unlinkat(dirfd, name, UnlinkatFlags::RemoveDir)?))
}

/**
Rename the entry `name` of the directory `dirfd` to `new_name` in the
directory `new_dirfd` (`renameat2`), both single entry names, not paths.
An existing `new_name` is replaced, atomically, unless `flags` holds
`RENAME_NOREPLACE` (`EEXIST` then); `RENAME_EXCHANGE` swaps the two
entries instead, which must both exist. A directory can only replace an
empty directory (`ENOTEMPTY`, `EISDIR` / `ENOTDIR` across kinds), a move
must stay on one filesystem (`EXDEV`), and a directory cannot move into
itself (`EINVAL`). The entry itself is moved: a symlink, not its target.
*/
pub fn rename_at<Fd1: AsFd, P1: ?Sized + NixPath, Fd2: AsFd, P2: ?Sized + NixPath>(
    dirfd: Fd1,
    name: &P1,
    new_dirfd: Fd2,
    new_name: &P2,
    flags: RenameFlags,
) -> io::Result<()> {
    with_entry_name(name, |name: &CStr| {
        with_entry_name(new_name, |new_name: &CStr| {
            // the syscall, not the libc wrapper: glibc has `renameat2()` (since 2.28), musl has none
            // SAFETY: both names are valid C strings and both fds borrowed for the call's duration
            let rc: libc::c_long = unsafe {
                libc::syscall(
                    libc::SYS_renameat2,
                    dirfd.as_fd().as_raw_fd(),
                    name.as_ptr(),
                    new_dirfd.as_fd().as_raw_fd(),
                    new_name.as_ptr(),
                    flags.bits(),
                )
            };
            match rc {
                0 => Ok(()),
                _ => Err(io::Error::last_os_error()),
            }
        })
    })
}

/**
`statx(2)` of the open file `fd` itself (`AT_EMPTY_PATH`; an `O_PATH` fd
will do), for what `stat` does not carry: the birth time, the mount id,
the attribute bits. `mask` names the fields wanted ([STATX_WITH_BTIME]:
the `stat` fields plus the birth time); `stx_mask` in the result says
which fields the filesystem gave (the kernel may fill more than asked,
and a field it does not report is not to be read), so a birth time is
read through [birth_time]. The sync mode is
`AT_STATX_SYNC_AS_STAT`, which is what `fstat` does on a network
filesystem. Fails with `ENOSYS` on a kernel before 4.11.
*/
pub fn fstatx<Fd: AsFd>(fd: Fd, mask: u32) -> io::Result<libc::statx> {
    statx_raw(fd.as_fd().as_raw_fd(), c"", libc::AT_EMPTY_PATH, mask)
}

/**
`statx(2)` of the entry `name` in the directory `dirfd`, never following
a symlink (the link itself is described): the `statx` counterpart of
`fstatat` with `AT_SYMLINK_NOFOLLOW`. See [fstatx] for `mask` and the
result.

`name` is a single entry name, not a path (see [DirHandle::lookup]):
`statx` has no `RESOLVE_BENEATH`, so a path would be resolved like any
other - an absolute one without regard to `dirfd`, a `..` out of it, a
symlink in an inner component followed. `InvalidInput` for anything but
a name; [fstatx] describes `dirfd` itself.
*/
pub fn statx_at<Fd: AsFd, P: ?Sized + NixPath>(dirfd: Fd, name: &P, mask: u32) -> io::Result<libc::statx> {
    let fd: RawFd = dirfd.as_fd().as_raw_fd();
    with_entry_name(name, |name: &CStr| statx_raw(fd, name, libc::AT_SYMLINK_NOFOLLOW, mask))
}

/**
The birth (creation) time in a `statx` result as `(secs, nsecs)` since
the epoch, when the filesystem keeps one (`STATX_BTIME` in `stx_mask`:
ext4 with 256-byte inodes, XFS v5, Btrfs, ZFS, tmpfs; not ext3-era
ext4, not every NFS). The kernel sets it when the inode is created and
offers no way to change it, unlike `mtime`: a file whose birth time is
younger than its content claims was put there after the fact.
*/
pub fn birth_time(st: &libc::statx) -> Option<(i64, i64)> {
    (st.stx_mask & libc::STATX_BTIME != 0).then(|| (st.stx_btime.tv_sec, i64::from(st.stx_btime.tv_nsec)))
}

/// The raw `statx` call; `AT_STATX_SYNC_AS_STAT` is always set.
fn statx_raw(dirfd: RawFd, path: &CStr, flags: libc::c_int, mask: u32) -> io::Result<libc::statx> {
    // all-zero is a valid statx (an empty mask), and the kernel fills the whole struct on success
    let mut st: libc::statx = unsafe { mem::zeroed() };
    let flags: libc::c_int = flags | libc::AT_STATX_SYNC_AS_STAT;
    // SAFETY: `path` is a valid C string and `st` a writable statx for the call's duration
    let rc: libc::c_int = unsafe { libc::statx(dirfd, path.as_ptr(), flags, mask, &mut st) };
    if rc == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(st)
}

/// Open a file and return its handle.
#[expect(dead_code)]
fn get_file_handle(path: &Path) -> io::Result<File> {
    OpenOptions::new().read(true).open(path)
}

/**
Order-independent accumulator of per-entry xxh3 digests - one per entry
class (dirs / files) of a [DirectoryState]. The per-entry digests cover
`(name, inode, typenum)`, so the same set of entries always folds to the
same combined digest regardless of `readdir` order.

Two commutative folds (wrapping sum and xor) plus the count are mixed
through xxh3 in `finish()`. Either fold alone would let trivially
constructed multisets collide (`{a, b}` vs `{c, d}` with `a + b == c + d`);
the pair requires simultaneous sum *and* xor equality. This is a
change-detection fingerprint, not a cryptographic commitment.

Replaces the v0.4 scheme (collect every digest, sort, hash the sequence):
O(1) memory and O(n) time per pass instead of an 8-bytes-per-entry `Vec`
and an `n log n` sort. Digests are therefore not comparable across the
0.4 / 0.5 boundary.

This is the single source of truth for [DirectoryState] hashing - both
the lazy in-iterator computation and `directory_state()` go through it,
which keeps the two paths comparable.
*/
#[derive(Debug, Default)]
struct DigestFold {
    sum: u64,
    xor: u64,
    n: usize,
}

impl DigestFold {
    #[inline]
    fn push(&mut self, digest: u64) {
        self.sum = self.sum.wrapping_add(digest);
        self.xor ^= digest;
        self.n += 1;
    }

    /// Number of digests folded in so far.
    #[inline]
    fn len(&self) -> usize {
        self.n
    }

    /// The combined digest.
    fn finish(&self) -> u64 {
        let mut xxh: QuickXxh3Hasher = QuickXxh3Hasher::new();
        xxh.write_u64(self.sum);
        xxh.write_u64(self.xor);
        xxh.write_u64(self.n as u64);
        xxh.finish()
    }
}

/**
Return the state of a directory as a [DirectoryState] object.

This pass never finalizes the handle's stored state (that side effect
belongs to `DirHandle::state_changed`), and only accumulates 8 bytes per
entry instead of materializing the listing. A `readdir` error ends the
listing early, in which case we return the error instead of a partial
(and therefore wrong) state.
*/
#[instrument(level = "trace", skip_all, ret)]
fn directory_state(dir: &mut DirHandle) -> io::Result<DirectoryState> {
    // both stamped before the first readdir - see `state_changed_fast()`
    let stamp: Option<DirStamp> = DirStamp::of(&dir.fd);
    let started: TimeSinceEpoch = TimeSinceEpoch::new();
    let mut d_fold: DigestFold = DigestFold::default();
    let mut f_fold: DigestFold = DigestFold::default();
    let mut iter: DirHandleIter = DirHandleIter::with_update(dir, false, false).plain();
    for entry in iter.by_ref() {
        match entry.file_type() {
            Some(Type::Directory) => d_fold.push(entry.xxh3_digest()),
            _ => f_fold.push(entry.xxh3_digest()),
        }
    }
    if let Some(errno) = iter.error() {
        return Err(io::Error::from_raw_os_error(errno as i32));
    }
    Ok(DirectoryState::from_pass(&d_fold, &f_fold, started, stamp))
}

/* ################################# TESTS ################################# */

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{hash_map::DefaultHasher, HashSet};
    use std::ffi::CString;

    fn siphash<T: Hash>(item: &T) -> u64 {
        let mut hasher: DefaultHasher = DefaultHasher::new();
        item.hash(&mut hasher);
        hasher.finish()
    }

    #[test]
    fn dirfd_state_machine() {
        let fd = DirFd::default();
        assert!(!fd.is_open());
        assert_eq!(fd.fd(), UNINIT_FD);
        assert!(fd.path().is_err(), "uninit fd must not resolve");

        assert_eq!(fd.set(5), Ok(5));
        assert!(fd.is_open());
        assert_eq!(fd.set(7), Err(5), "set() must refuse to overwrite an open fd");

        fd.clear();
        assert!(!fd.is_open());
        assert_eq!(fd.fd(), !5, "stale encoding is bitwise NOT of the old fd");
        assert!(fd.path().is_err(), "stale fd must not resolve");

        fd.clear();
        assert_eq!(fd.fd(), UNINIT_FD, "second clear() buries the stale fd");

        // fd 0 is a valid open fd and its stale marker (-1) stays distinct
        // from the uninitialized sentinel
        let zero = DirFd::from(0);
        assert!(zero.is_open());
        zero.clear();
        assert_eq!(zero.fd(), -1);
        assert!(!zero.is_open());
        assert_eq!(zero.set(3), Ok(3), "stale fd may be overwritten");
    }

    #[test]
    fn dirfd_new_borrows_the_fd() {
        let dir: File = File::open(std::env::temp_dir()).unwrap();
        let fd: DirFd = DirFd::new(&dir);
        assert_eq!(fd.fd(), dir.as_raw_fd());
        assert!(unsafe { libc::fcntl(fd.fd(), libc::F_GETFD) } >= 0, "fd must stay open");
        assert!(fd.path().is_ok());
        // `dir` is alive for the whole borrow
        assert_eq!(unsafe { fd.borrow_fd() }.as_raw_fd(), dir.as_raw_fd());
    }

    #[test]
    fn dirfd_borrow_fd_panics_when_not_open() {
        let fd = DirFd::default();
        let res = std::panic::catch_unwind(|| {
            let _ = unsafe { fd.borrow_fd() };
        });
        assert!(res.is_err(), "borrow_fd on a closed DirFd must panic, not be UB");
        let stale = DirFd::from(0);
        stale.clear();
        assert!(!stale.is_open());
        let res = std::panic::catch_unwind(|| {
            let _ = unsafe { stale.borrow_fd() };
        });
        assert!(res.is_err(), "borrow_fd on a stale DirFd must panic, not be UB");
    }

    #[test]
    #[rustfmt::skip]
    fn entry_type_classification() {
        assert!(EntryType(libc::S_IFDIR | 0o755).is_dir());
        assert!(EntryType(libc::S_IFREG | 0o644).is_file());
        assert!(EntryType(libc::S_IFLNK | 0o777).is_symlink());
        assert_eq!(EntryType(libc::S_IFDIR).entry_t(),  Some(Type::Directory));
        assert_eq!(EntryType(libc::S_IFREG).entry_t(),  Some(Type::File));
        assert_eq!(EntryType(libc::S_IFLNK).entry_t(),  Some(Type::Symlink));
        assert_eq!(EntryType(libc::S_IFIFO).entry_t(),  Some(Type::Fifo));
        assert_eq!(EntryType(libc::S_IFSOCK).entry_t(), Some(Type::Socket));
        assert_eq!(EntryType(libc::S_IFBLK).entry_t(),  Some(Type::BlockDevice));
        assert_eq!(EntryType(libc::S_IFCHR).entry_t(),  Some(Type::CharacterDevice));
        assert_eq!(EntryType(0).entry_t(), None, "DT_UNKNOWN-ish mode has no type");
    }

    #[test]
    #[rustfmt::skip]
    fn typenums_are_pinned() {
        // the digest scheme depends on these exact numbers (the kernel's
        // d_type ABI) - they must never drift with nix's enum order
        assert_eq!(TYPENUM_UNKNOWN, 0);
        assert_eq!(TYPENUM_FIFO,    1);
        assert_eq!(TYPENUM_CHR,     2);
        assert_eq!(TYPENUM_DIR,     4);
        assert_eq!(TYPENUM_BLK,     6);
        assert_eq!(TYPENUM_REG,     8);
        assert_eq!(TYPENUM_LNK,    10);
        assert_eq!(TYPENUM_SOCK,   12);
    }

    #[test]
    fn file_type_falls_back_to_stat_without_d_type() {
        /*
        Filesystems that report DT_UNKNOWN (XFS without ftype, some NFS)
        are not available here, so simulate one: rebuild each entry with
        `d_type: None` and an empty stat cache, and check that the
        `fstatat` fallback resolves the same type as `d_type` did.
        */
        let dir: PathBuf = std::env::temp_dir()
            .join(format!("dirhandle-unit-{}-dtype", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("plain"), b"x").unwrap();
        std::fs::create_dir(dir.join("sub")).unwrap();
        std::os::unix::fs::symlink("plain", dir.join("link")).unwrap();

        let mut h = DirHandle::new(&dir).unwrap();
        let mut seen: usize = 0;
        for e in h.iter() {
            let via_dtype: Option<Type> = e.file_type();
            assert!(via_dtype.is_some(), "tmpfs/ext4 must report d_type for {e:?}");
            let untyped = EntryExt {
                d_type: None,
                stat: OnceLock::new(),
                ..e.clone()
            };
            assert!(!untyped.is_statted());
            assert_eq!(untyped.d_type(), None);
            assert_eq!(untyped.file_type(), via_dtype, "fallback must agree for {e:?}");
            assert!(untyped.is_statted(), "fallback must go through stat()");
            assert_eq!(untyped.typenum(), e.typenum());
            assert_eq!(untyped.is_dir(), e.is_dir());
            assert_eq!(untyped.is_symlink(), e.is_symlink());
            seen += 1;
        }
        assert_eq!(seen, 3);

        // d_type unknown AND stat failing: yielded as "type unknown", counted
        // as a non-directory, typenum = DT_UNKNOWN
        let dirfd: BorrowedFd = h.fd.as_fd();
        let ghost = EntryExt {
            name: EntryName::new(c"does-not-exist"),
            ino: 0,
            d_type: None,
            dirfd,
            stat: OnceLock::new(),
        };
        assert_eq!(ghost.file_type(), None);
        assert_eq!(ghost.typenum(), TYPENUM_UNKNOWN);
        assert!(!ghost.is_dir());
        assert_eq!(ghost.len(), 0);
        assert!(ghost.is_statted(), "the failed stat must be cached too");

        drop(h);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn entry_digest_covers_name_ino_type() {
        /*
        Each of name, inode and type must move the digest on its own - it
        feeds every stored DirectoryState. Lengths straddle the inline name
        cap, xxh3's 16 / 128 / 240-byte input boundaries and NAME_MAX.
        */
        let h = DirHandle::new(std::env::temp_dir()).unwrap();
        let entry = |name: &CStr, ino: u64, d_type: Type| EntryExt {
            name: EntryName::new(name),
            ino,
            d_type: Some(d_type),
            dirfd: h.fd.as_fd(),
            stat: OnceLock::new(),
        };
        let ino: u64 = 0x0123_4567_89ab_cdef;
        let mut seen: HashSet<u64> = HashSet::new();
        for len in [0usize, 1, 8, 9, 16, 17, 38, 39, 128, 129, 231, 232, 240, 241, 255, 256, 300] {
            let name: CString = CString::new(vec![b'a' + (len % 26) as u8; len]).unwrap();
            let digest: u64 = entry(&name, ino, Type::File).xxh3_digest();
            assert!(seen.insert(digest), "name length {len}");
            assert_ne!(digest, entry(&name, ino ^ 1, Type::File).xxh3_digest(), "ino, length {len}");
            assert_ne!(digest, entry(&name, ino, Type::Symlink).xxh3_digest(), "type, length {len}");
        }
        // a change here is a digest scheme change (version note in state-tracking.md)
        assert_eq!(entry(c"pinned-entry.dat", ino, Type::File).xxh3_digest(), 0xadc0_416b_4a9e_fea2);
    }

    #[test]
    fn detached_entry_keeps_cache_and_digest_but_fetches_nothing() {
        let dir: PathBuf = std::env::temp_dir()
            .join(format!("dirhandle-unit-{}-detach", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("plain"), b"xyz").unwrap();

        let h = DirHandle::new(&dir).unwrap();
        let e: EntryExt = h.lookup("plain").unwrap();
        // without d_type and without a cached stat, a detached entry has no type
        let untyped = EntryExt { d_type: None, stat: OnceLock::new(), ..e.clone() };
        let bare: EntryOwned = untyped.detach();
        assert!(!bare.is_statted());
        assert_eq!(bare.file_type(), None, "no fd to fstatat against");
        assert_eq!(bare.len(), 0);
        assert_eq!(bare.typenum(), TYPENUM_UNKNOWN);
        // the borrowed entry can still stat, and a detach then carries it
        assert_eq!(untyped.file_type(), Some(Type::File));
        let statted: EntryOwned = untyped.detach();
        assert!(statted.is_statted());
        assert_eq!(statted.file_type(), Some(Type::File));
        assert_eq!(statted.len(), 3);
        assert_eq!(statted.dev(), e.dev());
        // identity, digest and the stable hash agree with the borrowed entry
        assert_eq!(statted.xxh3_digest(), e.xxh3_digest());
        assert_eq!(siphash(&statted), siphash(&e));
        assert_eq!((statted.name_as_bytes(), statted.ino()), (e.name_as_bytes(), e.ino()));
        assert_eq!(bare, statted, "equality is over (name, ino) alone");
        // a failed stat is carried as such, not retried
        let ghost = EntryExt {
            name: EntryName::new(c"does-not-exist"),
            ino: 0,
            d_type: None,
            dirfd: h.fd.as_fd(),
            stat: OnceLock::new(),
        };
        assert_eq!(ghost.stat(), None);
        let ghost: EntryOwned = ghost.into_detached();
        assert!(ghost.is_statted());
        assert_eq!(ghost.stat_ref(), None);
        // attached again, the entry opens and stats as before
        let back: EntryExt = statted.attach(h.fd.as_fd());
        assert_eq!(back, e);
        assert_eq!(back.read().unwrap().metadata().unwrap().len(), 3);

        drop(h);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn entry_ext_is_compact() {
        // the whole point of v0.5.0's EntryExt: ~80 bytes, not ~440
        assert_eq!(std::mem::size_of::<EntryName>(), 48);
        assert!(std::mem::size_of::<EntryExt>() <= 80, "{}", std::mem::size_of::<EntryExt>());
        assert!(std::mem::size_of::<EntryOwned>() <= 80, "{}", std::mem::size_of::<EntryOwned>());
    }

    #[test]
    fn entry_name_inline_and_heap() {
        let short: &CStr = c"short.txt";
        let exact: &CStr = c"12345678901234567890123456789012345678"; // 38 = cap - 1
        let long: &CStr = c"123456789012345678901234567890123456789"; // 39 -> heap
        for (cs, inline) in [(short, true), (exact, true), (long, false)] {
            let n: EntryName = EntryName::new(cs);
            assert_eq!(matches!(n, EntryName::Inline { .. }), inline, "{cs:?}");
            assert_eq!(n.as_cstr(), cs);
            assert_eq!(n.as_bytes(), cs.to_bytes());
            assert_eq!(n.with_nul(), cs.to_bytes_with_nul());
        }
        let empty: EntryName = EntryName::new(c"");
        assert_eq!(empty.as_bytes(), b"");
        assert_eq!(empty.as_cstr(), c"");
    }

    #[test]
    fn state_changed_fast_trusts_only_an_unchanged_settled_stamp() {
        let dir: PathBuf = std::env::temp_dir()
            .join(format!("dirhandle-unit-{}-fast-path", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("f1"), b"1").unwrap();

        /*
        Backdate the directory mtime first, so the change further down moves
        it deterministically - on any timestamp granularity.
        */
        let mut h = DirHandle::new(&dir).unwrap();
        let past = libc::timespec { tv_sec: 1_000_000, tv_nsec: 0 };
        let times: [libc::timespec; 2] = [past, past];
        assert_eq!(unsafe { libc::futimens(h.as_raw_fd(), times.as_ptr()) }, 0);
        assert!(!h.state_changed_fast().unwrap(), "baseline");
        assert!(h.state.stamp.is_some(), "the baseline pass must record a stamp");

        /*
        Settled baseline, untouched directory: answered by the fstat alone.
        The stored count is forged, so a full comparison would report a
        change - only the early return yields `false` here.
        */
        let far_future = TimeSinceEpoch::new_from(TimeSinceEpoch::new().get() + 1e6);
        h.state.when = Some(far_future);
        h.state.files = 99;
        assert!(!h.state_changed_fast().unwrap(), "pre-check must short-circuit");
        assert_eq!(h.state.files, 99, "short-circuit must not touch the stored state");

        /*
        A real change moves the directory's timestamps, which forces the full
        comparison although they are still "clearly older" than the baseline
        - what a filesystem clock lagging ours looks like (NFS server skew,
        stale attribute cache). The old wall-clock check answered `false`.
        */
        h.state.files = 1;
        std::fs::write(dir.join("f2"), b"2").unwrap();
        h.state.when = Some(far_future);
        assert!(h.state_changed_fast().unwrap(), "moved stamp must force the full check");
        assert_eq!(h.state.files, 2);

        /*
        That fresh baseline is racy (the directory changed just before the
        pass): a change in the same timestamp granule would leave the stamp
        as-is, so an unchanged stamp must not be trusted yet.
        */
        h.state.files = 99;
        assert!(h.state_changed_fast().unwrap(), "racy stamp must force the full check");
        assert_eq!(h.state.files, 2);

        drop(h);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn state_changed_fast_ctime_catches_an_mtime_put_back() {
        /*
        What the ctime half of the stamp is for: an entry is added and the
        directory's mtime set back to exactly the stamped one. Only the
        ctime, which the caller cannot set, has moved then.
        */
        let dir: PathBuf = std::env::temp_dir()
            .join(format!("dirhandle-unit-{}-ctime", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("f1"), b"1").unwrap();

        let mut h = DirHandle::new(&dir).unwrap();
        assert!(!h.state_changed_fast().unwrap(), "baseline");
        let stamp: DirStamp = h.state.stamp.unwrap();
        // settle the baseline, as two seconds of waiting would
        let far_future = TimeSinceEpoch::new_from(TimeSinceEpoch::new().get() + 1e6);
        h.state.when = Some(far_future);
        assert!(!h.state_changed_fast().unwrap(), "settled and untouched");

        // the ctime must not land in the stamp's own granule
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(dir.join("f2"), b"2").unwrap();
        let back = libc::timespec { tv_sec: stamp.mtime.0, tv_nsec: stamp.mtime.1 };
        let times: [libc::timespec; 2] = [back, back];
        assert_eq!(unsafe { libc::futimens(h.as_raw_fd(), times.as_ptr()) }, 0);
        let now: DirStamp = DirStamp::from(&h.stat().unwrap());
        assert_eq!(now.mtime, stamp.mtime, "the mtime is the stamped one again");
        assert_ne!(now.ctime, stamp.ctime, "the ctime is not");
        assert!(h.state_changed_fast().unwrap(), "the ctime must force the full check");
        assert_eq!(h.state.files, 2);

        drop(h);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn state_when_is_the_start_of_the_pass() {
        let mut h = DirHandle::new(std::env::temp_dir()).unwrap();
        let mut it: DirHandleIter = h.iter();
        let built: f64 = TimeSinceEpoch::new().get();
        std::thread::sleep(std::time::Duration::from_millis(30));
        let _ = it.by_ref().count();
        assert!(it.error().is_none());
        drop(it);
        let when: f64 = h.state.when.expect("a complete pass finalizes").get();
        assert!(when <= built, "when {when} must not be later than the pass start {built}");
        // and the explicit pass likewise
        let before: f64 = TimeSinceEpoch::new().get();
        let state: DirectoryState = h.state_current().unwrap();
        let when: f64 = state.when.unwrap().get();
        assert!(when >= before && when <= TimeSinceEpoch::new().get());
    }

    #[test]
    fn state_changed_fast_does_not_trust_procfs_stamps() {
        /*
        A directory of procfs: entries come and go, its timestamps stand
        still. The threads of this process, as a thread id is not handed
        out again soon - the other tests open and close fds meanwhile,
        and a number freed and taken again would leave `fd/` as it was.
        */
        let Ok(mut h) = DirHandle::new("/proc/self/task") else { return };
        assert!(!h.state_changed_fast().unwrap(), "baseline");
        assert!(h.state.stamp.is_some());
        let far_future = TimeSinceEpoch::new_from(TimeSinceEpoch::new().get() + 1e6);
        h.state.when = Some(far_future);
        let (hold, held) = std::sync::mpsc::channel::<()>();
        let extra = std::thread::spawn(move || held.recv());
        let now: DirStamp = DirStamp::from(&h.stat().unwrap());
        // (a procfs that does move them would have nothing to show)
        if Some(now) == h.state.stamp {
            assert!(h.state_changed_fast().unwrap(), "a new thread must be seen");
            assert_eq!(h.stamps, Some(false));
        }
        drop(hold);
        let _ = extra.join();

        // an ordinary directory is trusted
        let mut h = DirHandle::new(std::env::temp_dir()).unwrap();
        assert!(h.stamps_follow_entries());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn directory_state_serde_round_trip() {
        let mut h = DirHandle::new(std::env::temp_dir()).unwrap();
        assert!(!h.state_changed().unwrap());
        let state: DirectoryState = h.state().clone();
        assert!(state.stamp.is_some());
        let json: String = serde_json::to_string(&state).unwrap();
        assert!(!json.contains("stamp"), "the stamp must not travel: {json}");
        let back: DirectoryState = serde_json::from_str(&json).unwrap();
        assert_eq!(back, state, "content fields round-trip");
        // (serde_json reads an f64 back to within one ulp unless built with `float_roundtrip`)
        let (was, is): (f64, f64) = (state.when().unwrap().get(), back.when().unwrap().get());
        assert!((was - is).abs() < 1e-6, "when: {was} became {is}");
        assert!(back.stamp.is_none(), "a deserialized state starts without a stamp");
        // StateChange too, with its delta
        let change: StateChange = StateChange::FileNum(-3);
        let json: String = serde_json::to_string(&change).unwrap();
        assert_eq!(serde_json::from_str::<StateChange>(&json).unwrap(), change);
    }

    #[cfg(feature = "size_of")]
    #[test]
    fn size_of_a_handle_is_its_struct() {
        // no libc stream behind a handle: nothing on the heap, listed or not
        let mut h = DirHandle::new(std::env::temp_dir()).unwrap();
        let _ = h.iter().count();
        let total = h.size_of();
        assert_eq!(total.total_bytes(), size_of::<DirHandle>());
        assert_eq!(total.distinct_allocations(), 0);
    }

    /// A `linux_dirent64` record as the kernel lays one out, padded to 8 bytes.
    fn dirent(ino: u64, d_type: u8, name: &[u8]) -> Vec<u8> {
        let reclen: usize = (DIRENT_NAME_AT + name.len() + 1).next_multiple_of(8);
        let mut rec: Vec<u8> = vec![0; reclen];
        rec[..8].copy_from_slice(&ino.to_ne_bytes());
        rec[16..18].copy_from_slice(&(reclen as u16).to_ne_bytes());
        rec[18] = d_type;
        rec[DIRENT_NAME_AT..DIRENT_NAME_AT + name.len()].copy_from_slice(name);
        rec
    }

    /// A reader over `h` that holds `bytes` as if one `getdents64` had read them.
    fn reader_over<'h>(h: &'h mut DirHandle, bytes: &[u8], skip_dots: bool) -> DirReader<'h> {
        let mut reader: DirReader<'h> = DirReader::new(h, skip_dots);
        let mut buf: Box<[u8]> = vec![0; DIR_BUF_SIZE].into_boxed_slice();
        buf[..bytes.len()].copy_from_slice(bytes);
        (reader.buf, reader.end) = (Some(buf), bytes.len());
        reader
    }

    #[test]
    fn reader_parses_records_in_place() {
        let mut h = DirHandle::new(std::env::temp_dir()).unwrap();
        let long: Vec<u8> = vec![b'n'; 255];
        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend(dirent(1, libc::DT_DIR, b"."));
        bytes.extend(dirent(2, libc::DT_DIR, b".."));
        bytes.extend(dirent(77, libc::DT_REG, b"a"));
        bytes.extend(dirent(78, libc::DT_UNKNOWN, b"..."));
        bytes.extend(dirent(u64::MAX, libc::DT_LNK, &long));
        bytes.extend(dirent(80, 99, b"sub"));

        let mut reader = reader_over(&mut h, &bytes, true);
        assert!(reader.settle());
        assert!(reader.settle(), "settling twice stays on the record");
        let rec: DirRecord = reader.record();
        assert_eq!((rec.name, rec.ino, rec.d_type), (&b"a\0"[..], 77, libc::DT_REG));
        let a: EntryExt = reader.next_entry().unwrap();
        assert_eq!((a.name_as_bytes(), a.ino(), a.d_type()), (&b"a"[..], 77, Some(Type::File)));
        let dots: EntryExt = reader.next_entry().unwrap();
        assert_eq!((dots.name_as_bytes(), dots.d_type()), (&b"..."[..], None), "three dots is a name");
        let l: EntryExt = reader.next_entry().unwrap();
        assert_eq!((l.name_as_bytes(), l.ino(), l.d_type()), (&long[..], u64::MAX, Some(Type::Symlink)));
        assert_eq!(l.file_name().to_bytes(), &long[..]);
        let odd: EntryExt = reader.next_entry().unwrap();
        assert_eq!((odd.name_as_bytes(), odd.d_type()), (&b"sub"[..], None), "an undefined d_type is unknown");
        drop(reader);

        // the dots, when asked for
        let mut reader = reader_over(&mut h, &bytes, false);
        let names: Vec<Vec<u8>> = std::iter::from_fn(|| {
            reader.settle().then(|| {
                let name: Vec<u8> = reader.record().name.to_vec();
                reader.advance();
                name
            })
        })
        .take(2)
        .collect();
        assert_eq!(names, [b".\0".to_vec(), b"..\0".to_vec()]);
    }

    #[test]
    fn record_name_len_finds_the_first_nul() {
        for len in 1..=70usize {
            let name: Vec<u8> = (0..len).map(|i| b'a' + (i % 26) as u8).collect();
            for d_type in [libc::DT_UNKNOWN, libc::DT_REG] {
                let rec: Vec<u8> = dirent(0, d_type, &name);
                assert_eq!(record_name_len(&rec), Some(len), "len {len}");
                // a NUL inside the name ends it there
                for cut in 0..len {
                    let mut short: Vec<u8> = rec.clone();
                    short[DIRENT_NAME_AT + cut] = 0;
                    assert_eq!(record_name_len(&short), Some(cut), "len {len} cut {cut}");
                }
                // no NUL at all, and records that are not a multiple of eight long
                let mut full: Vec<u8> = rec.clone();
                full[DIRENT_NAME_AT..].fill(b'x');
                assert_eq!(record_name_len(&full), None, "len {len}");
                for odd in 1..8 {
                    let mut longer: Vec<u8> = full.clone();
                    longer.extend(std::iter::repeat_n(b'y', odd));
                    assert_eq!(record_name_len(&longer), None);
                    *longer.last_mut().unwrap() = 0;
                    assert_eq!(record_name_len(&longer), Some(longer.len() - 1 - DIRENT_NAME_AT));
                }
            }
        }
        // the shortest record there is: a header and one byte
        assert_eq!(record_name_len(&[0; DIRENT_NAME_AT + 1]), Some(0));
        assert_eq!(record_name_len(&[1; DIRENT_NAME_AT + 1]), None);
    }

    #[test]
    fn reader_ends_with_eio_on_a_record_it_cannot_trust() {
        let mut h = DirHandle::new(std::env::temp_dir()).unwrap();
        let good: Vec<u8> = dirent(5, libc::DT_REG, b"good");
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("a record that ends past the bytes read", {
                let mut b = dirent(6, libc::DT_REG, b"cut");
                b.truncate(b.len() - 1);
                b
            }),
            ("a record shorter than its header", {
                let mut b = dirent(6, libc::DT_REG, b"x");
                b[16..18].copy_from_slice(&8u16.to_ne_bytes());
                b
            }),
            ("a zero length", {
                let mut b = dirent(6, libc::DT_REG, b"x");
                b[16..18].copy_from_slice(&0u16.to_ne_bytes());
                b
            }),
            ("a name without its NUL", {
                let mut b = dirent(6, libc::DT_REG, b"abcde");
                b[DIRENT_NAME_AT..].fill(b'x');
                b
            }),
            ("less than a header", vec![1, 2, 3]),
        ];
        for (what, bad) in cases {
            let mut bytes: Vec<u8> = good.clone();
            bytes.extend(&bad);
            let mut reader = reader_over(&mut h, &bytes, true);
            assert_eq!(reader.next_entry().unwrap().name_as_bytes(), b"good", "{what}");
            assert!(reader.next_entry().is_none(), "{what}");
            assert_eq!(reader.error(), Some(Errno::EIO), "{what}");
            assert!(!reader.settle(), "{what}: the error stays");
            assert!(reader.buf.is_none(), "{what}: the buffer is given back");
        }
    }

    #[test]
    fn reader_keeps_its_buffer_for_the_pass_only() {
        let dir: PathBuf = std::env::temp_dir()
            .join(format!("dirhandle-unit-{}-reader", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // more than one buffer holds: about 280 bytes a record
        let n: usize = 2 * DIR_BUF_SIZE / 280 + 50;
        for i in 0..n {
            std::fs::write(dir.join(format!("{i:0250}")), b"").unwrap();
        }
        // on its own thread, so that the spare buffer is this test's alone
        std::thread::scope(|s| {
            s.spawn(|| {
                let spare = || -> bool {
                    let buf: Option<Box<[u8]>> = SPARE_BUF.take();
                    let has: bool = buf.is_some();
                    SPARE_BUF.set(buf);
                    has
                };
                let mut h = DirHandle::new(&dir).unwrap();
                assert!(!h.moved && !spare());
                let mut it: DirHandleIter = h.iter_untracked();
                assert!(it.inner.buf.is_none(), "nothing is read before the first next()");
                let first: EntryExt = it.next().unwrap();
                assert!(it.inner.buf.is_some() && !spare());
                let mut names: HashSet<Vec<u8>> = HashSet::from([first.name_as_bytes().to_vec()]);
                names.extend(it.by_ref().map(|e| e.name_as_bytes().to_vec()));
                assert_eq!(names.len(), n, "every entry once, across the refills");
                assert!(it.inner.buf.is_none() && spare(), "given back at the end of the directory");
                assert_eq!(it.error(), None);
                drop(it);
                assert!(h.moved);

                // a pass dropped midway gives it back too, and the next one starts over
                let mut it: DirHandleIter = h.iter_untracked();
                let _ = it.next();
                assert!(!spare());
                drop(it);
                assert!(spare());
                assert_eq!(h.iter_untracked().count(), n);
                assert_eq!(h.iter().count(), n, "the lookahead pass reads the same");
                assert_eq!((h.state.dirs, h.state.files), (0, n));
            });
        });
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plain_passes_do_not_allocate_the_lookahead_buffer() {
        let mut h = DirHandle::new(std::env::temp_dir()).unwrap();
        let mut plain: DirHandleIter = DirHandleIter::with_update(&mut h, false, false).plain();
        let _ = plain.by_ref().count();
        assert_eq!(plain.buf.capacity(), 0, "plain mode must never touch the buffer");
        drop(plain);
        let mut buffered: DirHandleIter = h.iter();
        let n: usize = buffered.by_ref().count();
        if n > 0 {
            assert!(buffered.buf.capacity() >= LOOKAHEAD_BUFFER_SIZE, "one reserve on first fill");
        }
        // fused: a finished pass keeps answering None
        assert_eq!(buffered.next(), None);
        assert_eq!(buffered.size_hint(), (0, None));
    }

    #[test]
    fn digest_fold_is_order_independent() {
        let fold = |ds: &[u64]| -> u64 {
            let mut f: DigestFold = DigestFold::default();
            ds.iter().for_each(|d: &u64| f.push(*d));
            f.finish()
        };
        let a: u64 = fold(&[1, 2, 3]);
        assert_eq!(a, fold(&[3, 1, 2]), "same set must digest equal regardless of order");
        assert_ne!(a, fold(&[1, 2]), "different sets must differ");
        assert_eq!(fold(&[]), fold(&[]));
        assert_ne!(fold(&[]), a);
        // a sum-only fold would collide here (1 + 4 == 2 + 3); xor differs
        assert_ne!(fold(&[1, 4]), fold(&[2, 3]));
        // sum and xor both 0, only the count tells these apart
        assert_ne!(fold(&[0]), fold(&[]));
        assert_ne!(fold(&[7, 7]), fold(&[]));
    }

    #[test]
    fn stat_time_conversion() {
        let t: f64 = stat_time(1_700_000_000, 500_000_000).get();
        assert!((t - 1_700_000_000.5).abs() < 1e-3, "got {t}");
        assert_eq!(stat_time(0, 0).get(), 0.0);
    }

    #[test]
    fn state_change_precedence_and_deltas() {
        let base = DirectoryState {
            dirs: 2,
            files: 10,
            hash_d: 0x1111,
            hash_f: 0x2222,
            when: None,
            stamp: None,
        };
        assert!(base.change(&base.clone()).is_same());

        // count changes win over hash changes, deltas are signed i64
        let mut more = base.clone();
        more.dirs = 5;
        more.hash_d = 0x9999;
        match base.change(&more) {
            StateChange::DirNum(d) => assert_eq!(d, 3),
            c => panic!("expected DirNum(3), got {c:?}"),
        }

        let mut fewer = base.clone();
        fewer.files = 4;
        match base.change(&fewer) {
            StateChange::FileNum(d) => assert_eq!(d, -6),
            c => panic!("expected FileNum(-6), got {c:?}"),
        }

        // same counts, different hash
        let mut hashed = base.clone();
        hashed.hash_f = 0xdead;
        assert!(matches!(base.change(&hashed), StateChange::FileHash));
        let mut hashed_d = base.clone();
        hashed_d.hash_d = 0xbeef;
        assert!(matches!(base.change(&hashed_d), StateChange::DirHash));
    }

    #[test]
    fn directory_state_eq_and_hash_ignore_snapshot_metadata() {
        let a = DirectoryState {
            dirs: 1,
            files: 2,
            hash_d: 3,
            hash_f: 4,
            when: None,
            stamp: None,
        };
        let mut b = a.clone();
        b.when = Some(TimeSinceEpoch::new());
        b.stamp = Some(DirStamp { mtime: (1, 2), ctime: (3, 4) });
        assert_eq!(a, b, "Eq must ignore `when` and `stamp`");
        assert_eq!(siphash(&a), siphash(&b), "Hash must agree with Eq");
        assert_eq!(a.hash_all(), b.hash_all());
    }
}
