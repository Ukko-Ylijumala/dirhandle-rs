// Copyright (c) 2026 Mikko Tanner. All rights reserved.
//
// Integration tests for the public dirhandle API. Each test works in its
// own unique temp directory (tests run in parallel), cleaned up on drop.

use dirhandle::{
    birth_time, fstatx, mkdir_at, open_regular_at, open_regular_statx_at, partition_dirs_first, path_fd_at,
    path_fd_beneath, path_fd_of, rename_at, rmdir_at, statx_at, unlink_at, DirHandle, DirectoryState, EntryExt,
    EntryOwned, EntryType, OpenHandles, RenameFlags, StateChange, STATX_WITH_BTIME,
    nix::sys::stat::Mode,
};
use std::collections::hash_map::DefaultHasher;
use std::ffi::{CString, OsStr};
use std::fs;
use std::hash::{Hash, Hasher};
use std::io::{ErrorKind, Read};
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

/* ############################### HELPERS ################################# */

/// Self-cleaning unique temp directory for one test.
struct TestDir(PathBuf);

impl TestDir {
    fn new(tag: &str) -> Self {
        let dir: PathBuf =
            std::env::temp_dir().join(format!("dirhandle-test-{}-{tag}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        TestDir(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn file(&self, name: &str, content: &[u8]) -> PathBuf {
        let p: PathBuf = self.0.join(name);
        fs::write(&p, content).unwrap();
        p
    }

    fn subdir(&self, name: &str) -> PathBuf {
        let p: PathBuf = self.0.join(name);
        fs::create_dir(&p).unwrap();
        p
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn siphash<T: Hash>(item: &T) -> u64 {
    let mut hasher: DefaultHasher = DefaultHasher::new();
    item.hash(&mut hasher);
    hasher.finish()
}

fn has_cloexec(fd: i32) -> bool {
    let flags: i32 = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    assert!(flags >= 0, "F_GETFD failed");
    flags & libc::FD_CLOEXEC != 0
}

/// Whether the raw fd is open *and* refers to `path` - robust against the
/// number having been reused by a parallel test after a close.
fn fd_refers_to(fd: i32, path: &Path) -> bool {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut st) } != 0 {
        return false;
    }
    let md: fs::Metadata = fs::metadata(path).unwrap();
    st.st_dev == md.dev() && st.st_ino == md.ino()
}

/**
mkdir a chain of `depth` directories named `name` below `root`, each
relative to its parent's fd, ending in a `bottom` directory: a path longer
than `PATH_MAX` can be made no other way. Returns the chain's path
relative to `root` (without `bottom`).
*/
fn mkdir_chain(root: &DirHandle, name: &str, depth: usize) -> PathBuf {
    let c_name: CString = CString::new(name).unwrap();
    let mut at: OwnedFd = root.path_fd().unwrap();
    let mut rel: PathBuf = PathBuf::new();
    for _ in 0..depth {
        assert_eq!(unsafe { libc::mkdirat(at.as_raw_fd(), c_name.as_ptr(), 0o755) }, 0);
        let flags: i32 = libc::O_PATH | libc::O_DIRECTORY | libc::O_CLOEXEC;
        let fd: i32 = unsafe { libc::openat(at.as_raw_fd(), c_name.as_ptr(), flags) };
        assert!(fd >= 0, "openat of a chain link failed");
        at = unsafe { OwnedFd::from_raw_fd(fd) };
        rel.push(name);
    }
    assert_eq!(unsafe { libc::mkdirat(at.as_raw_fd(), c"bottom".as_ptr(), 0o755) }, 0);
    rel
}

/* ############################ PATH RESOLUTION ############################ */

#[test]
fn path_resolution_via_procfs() {
    let td = TestDir::new("path-resolution");
    td.file("plain.txt", b"hi");

    let mut h = DirHandle::new(td.path()).unwrap();
    let p: PathBuf = h.path().expect("path() must work with procfs mounted");
    assert_eq!(p, td.path().canonicalize().unwrap());

    // anything path-like opens: &str, &PathBuf, PathBuf, &OsStr
    let s: &str = td.path().to_str().unwrap();
    let owned: PathBuf = td.path().to_path_buf();
    assert_eq!(DirHandle::new(s).unwrap().path().unwrap(), p);
    assert_eq!(DirHandle::new(&owned).unwrap().path().unwrap(), p);
    assert_eq!(DirHandle::new(owned).unwrap().path().unwrap(), p);
    assert_eq!(DirHandle::new(td.path().as_os_str()).unwrap().path().unwrap(), p);
    assert_eq!(OpenHandles::new().open(s).unwrap().path().unwrap(), p);

    for e in h.iter() {
        let ep: PathBuf = e.path().expect("entry path() must resolve");
        assert!(ep.symlink_metadata().is_ok(), "bad entry path {ep:?}");
    }
}

#[test]
fn non_utf8_names_round_trip() {
    // try filesystems in order; some (e.g. ext4 casefold dirs, ZFS
    // utf8only) reject non-UTF-8 names with EILSEQ
    let raw: &OsStr = OsStr::from_bytes(b"bad\xff\xfename");
    let mut chosen: Option<PathBuf> = None;
    for base in [std::env::temp_dir(), PathBuf::from("/dev/shm")] {
        let dir: PathBuf = base.join(format!("dirhandle-test-{}-nonutf8", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        if fs::create_dir_all(&dir).is_err() {
            continue;
        }
        if fs::write(dir.join(raw), b"raw").is_ok() {
            chosen = Some(dir);
            break;
        }
        let _ = fs::remove_dir_all(&dir);
    }
    let Some(dir) = chosen else {
        eprintln!("SKIP: no available filesystem accepts non-UTF-8 names");
        return;
    };

    let mut h = DirHandle::new(&dir).unwrap();
    let mut seen: bool = false;
    for e in h.iter() {
        if e.name_as_bytes() == raw.as_bytes() {
            let ep: PathBuf = e.path().unwrap();
            assert_eq!(ep.file_name().unwrap().as_bytes(), raw.as_bytes());
            assert!(ep.symlink_metadata().is_ok(), "resolved path must exist");
            seen = true;
        }
    }
    assert!(seen, "non-UTF-8 entry must be yielded");
    drop(h);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn path_of_deleted_directory_is_not_found() {
    let td = TestDir::new("deleted-path");
    let sub: PathBuf = td.subdir("gone");
    let mut h = DirHandle::new(&sub).unwrap();
    assert_eq!(h.path().unwrap(), sub.canonicalize().unwrap());

    fs::remove_dir(&sub).unwrap();
    // the handle stays open and iterates as empty ...
    assert_eq!(h.iter().count(), 0);
    // ... but procfs would now resolve it to "<path> (deleted)", which must
    // not leak out as a path; both resolution entry points agree
    for res in [h.path(), h.fd().path()] {
        let err = res.expect_err("deleted directory must not resolve to a path");
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound, "{err}");
        assert!(!err.to_string().contains("(deleted)"), "procfs artefact leaked: {err}");
    }
}

/* ############################## OPEN FLAGS ############################### */

#[test]
fn fds_are_cloexec() {
    let td = TestDir::new("cloexec");
    td.file("f.txt", b"x");

    let mut h = DirHandle::new(td.path()).unwrap();
    assert!(has_cloexec(h.as_raw_fd()), "directory fd must be CLOEXEC");

    for e in h.iter() {
        if e.is_file() {
            let f = e.read().unwrap();
            assert!(has_cloexec(f.as_raw_fd()), "entry file fd must be CLOEXEC");
        }
    }
}

#[test]
fn fifo_is_rejected_fast() {
    let td = TestDir::new("fifo");
    let fifo: PathBuf = td.path().join("pipe");
    let c_path: CString = CString::new(fifo.as_os_str().as_bytes()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o644) }, 0);

    // without O_DIRECTORY this would block waiting for a writer
    let t0 = std::time::Instant::now();
    let res = DirHandle::new(&fifo);
    assert!(res.is_err(), "opening a FIFO as a directory must fail");
    assert!(t0.elapsed().as_secs() < 1, "FIFO open must not block");
}

/* ############################## ITERATION ################################ */

#[test]
fn iteration_basics() {
    let td = TestDir::new("iteration");
    td.file("b.txt", b"b");
    td.file("a.txt", b"a");
    td.subdir("zdir");
    td.subdir("adir");

    let mut h = DirHandle::new(td.path()).unwrap();

    // dots are filtered, everything else is yielded
    let names: Vec<String> = h.iter().map(|e| e.name()).collect();
    assert_eq!(names.len(), 4);
    assert!(!names.iter().any(|n| n == "." || n == ".."));

    // repeated iteration works (rewind), same entries each pass
    let pass2: Vec<String> = h.iter().map(|e| e.name()).collect();
    assert_eq!(names, pass2);

    // early drop must not leave the stream mid-way for the next pass
    {
        let mut it = h.iter();
        let _ = it.next();
        let _ = it.next();
    } // dropped early
    assert_eq!(h.iter().count(), 4, "full count after early drop");

    // iter_sorted: dirs first (alphabetical), then files (alphabetical)
    let sorted: Vec<String> = h.iter_sorted().map(|e| e.name()).collect();
    assert_eq!(sorted, ["adir", "zdir", "a.txt", "b.txt"]);

    /*
    entries() filtering. The EnhVecs have their own Drop, so each pair keeps
    `h` borrowed until it is dropped - shadowing alone does not end that, so
    the pairs are dropped explicitly before `h` is used again.
    */
    let (d, f) = h.try_entries(true, true).unwrap();
    assert_eq!((d.len(), f.len()), (2, 2));
    drop((d, f));
    let (d, f) = h.try_entries(true, false).unwrap();
    assert_eq!((d.len(), f.len()), (2, 0));
    drop((d, f));
    let (d, f) = h.try_entries(false, true).unwrap();
    assert_eq!((d.len(), f.len()), (0, 2));
    drop((d, f));
    let (d, f) = h.try_entries_sorted().unwrap();
    assert_eq!(d.iter().map(|e| e.name()).collect::<Vec<_>>(), ["adir", "zdir"]);
    assert_eq!(f.iter().map(|e| e.name()).collect::<Vec<_>>(), ["a.txt", "b.txt"]);
    drop((d, f));

    // iter_sorted() is a plain vec iterator: unused, it does not hold `h`
    let it = h.iter_sorted();
    assert_eq!(it.len(), 4);
    assert_eq!(it.error(), None);
    // ... and double-ended: files from the back, dirs from the front
    let mut it = h.iter_sorted();
    assert_eq!(it.next_back().unwrap().name(), "b.txt");
    assert_eq!(it.next().unwrap().name(), "adir");
    assert_eq!(it.len(), 2);
    drop(it);
    // the lookahead iterator reports its buffered entries as the lower bound
    let mut it = h.iter();
    assert_eq!(it.size_hint(), (0, None));
    let _ = it.next();
    assert_eq!(it.size_hint().0, 3, "the rest of the small directory is buffered");
    drop(it);
    assert_eq!(h.iter().count(), 4);

    // partition_dirs_first: directories first, the count says where they end
    let mut all: Vec<EntryExt> = h.iter_untracked().collect();
    let n: usize = partition_dirs_first(&mut all);
    assert_eq!(n, 2);
    assert!(all[..n].iter().all(|e| e.is_dir()));
    assert!(all[n..].iter().all(|e| !e.is_dir()));
    drop(all);

    // for_each operates on the raw stream, including `.` and `..`
    let mut raw_count: usize = 0;
    h.for_each(|_| raw_count += 1).unwrap();
    assert_eq!(raw_count, 6, "4 entries + . + ..");
    // and so does raw_iter(), an entry at a time
    let mut raw: Vec<String> = unsafe { h.raw_iter() }.map(|e| e.unwrap().name()).collect();
    raw.sort();
    assert_eq!(raw, [".", "..", "a.txt", "adir", "b.txt", "zdir"]);
    let dot: EntryExt = unsafe { h.raw_iter() }.map(Result::unwrap).find(|e| e.name_as_bytes() == b".").unwrap();
    assert!(dot.is_dir());
    assert_eq!(dot.ino(), fs::metadata(td.path()).unwrap().ino());
}

#[test]
fn untracked_iteration() {
    let td = TestDir::new("untracked");
    td.file("b.txt", b"b");
    td.file("a.txt", b"a");
    td.subdir("zdir");
    td.subdir("adir");

    let mut h = DirHandle::new(td.path()).unwrap();

    // straight readdir order: exactly the raw stream minus `.` and `..`
    let mut raw: Vec<Vec<u8>> = Vec::new();
    h.for_each(|e| raw.push(e.file_name().to_bytes().to_vec())).unwrap();
    raw.retain(|n| n.as_slice() != b"." && n.as_slice() != b"..");
    let untracked: Vec<Vec<u8>> = h.iter_untracked().map(|e| e.name_as_bytes().to_vec()).collect();
    assert_eq!(untracked, raw, "iter_untracked must yield readdir order");

    // the same entries as the tracked iterator, which may reorder them
    let mut tracked: Vec<Vec<u8>> = h.iter().map(|e| e.name_as_bytes().to_vec()).collect();
    let mut sorted: Vec<Vec<u8>> = untracked.clone();
    tracked.sort();
    sorted.sort();
    assert_eq!(sorted, tracked);

    // no state is computed, and an established one is left alone
    let mut fresh = DirHandle::new(td.path()).unwrap();
    assert_eq!(fresh.iter_untracked().count(), 4);
    assert_eq!(fresh.state(), &DirectoryState::default(), "untracked pass must not finalize");
    assert_eq!(fresh.iter().count(), 4);
    let established: DirectoryState = fresh.state().clone();
    assert_ne!(established, DirectoryState::default(), "tracked pass must still finalize");
    td.file("c.txt", b"c");
    assert_eq!(fresh.iter_untracked().count(), 5, "rewound and re-read");
    assert_eq!(fresh.state(), &established, "untracked pass must not touch the state");
    assert!(fresh.state_changed().unwrap(), "the tracked baseline still sees the change");
}

#[test]
fn readdir_error_ends_pass_without_finalizing() {
    /*
    Regression: nix 0.30 drove readdir_r(3), which reports errors through
    its return value, but nix only checked for -1 - so every readdir error
    looked like a clean end of stream, and the partial (here: empty)
    listing was finalized as the directory's state. Provoke a real
    getdents64 failure (ENOTDIR) by swapping a regular file in under the
    open DIR* stream.
    */
    let td = TestDir::new("readdir-error");
    let file: PathBuf = td.file("f.txt", b"x");
    td.subdir("sub");

    let mut h = DirHandle::new(td.path()).unwrap();
    let f = fs::File::open(&file).unwrap();
    assert!(unsafe { libc::dup2(f.as_raw_fd(), h.as_raw_fd()) } >= 0, "dup2 failed");

    let mut it = h.iter();
    assert_eq!(it.by_ref().count(), 0);
    assert_eq!(it.error().map(|e| e as i32), Some(libc::ENOTDIR), "error must surface");
    drop(it);
    assert_eq!(h.state(), &DirectoryState::default(), "a failed pass must not finalize");

    // the untracked pass reports the error the same way
    let mut it = h.iter_untracked();
    assert_eq!(it.by_ref().count(), 0);
    assert_eq!(it.error().map(|e| e as i32), Some(libc::ENOTDIR), "error must surface");
    drop(it);

    let err = h.state_current().expect_err("a partial listing must not pass as state");
    assert_eq!(err.raw_os_error(), Some(libc::ENOTDIR), "{err}");
    assert!(h.state_changed().is_err());
    assert_eq!(h.state(), &DirectoryState::default(), "baseline must stay untouched");

    // the collecting forms do not hand out a partial listing as the directory
    let err = h.try_entries(true, true).map(drop).expect_err("try_entries()");
    assert_eq!(err.raw_os_error(), Some(libc::ENOTDIR), "{err}");
    let err = h.try_entries_sorted().map(drop).expect_err("try_entries_sorted()");
    assert_eq!(err.raw_os_error(), Some(libc::ENOTDIR), "{err}");
    let sorted = h.iter_sorted();
    assert_eq!(sorted.error().map(|e| e as i32), Some(libc::ENOTDIR));
    assert_eq!(sorted.len(), 0);
    let mut seen: usize = 0;
    let err = h.for_each(|_| seen += 1).expect_err("for_each()");
    assert_eq!((err.raw_os_error(), seen), (Some(libc::ENOTDIR), 0), "{err}");
    // the raw pass yields the error once, as its last item
    let mut raw = unsafe { h.raw_iter() };
    assert_eq!(raw.next().map(|r| r.map(drop).map_err(|e| e as i32)), Some(Err(libc::ENOTDIR)));
    assert!(raw.next().is_none() && raw.next().is_none());
}

/* ############################ ENTRY IDENTITY ############################# */

#[test]
fn entry_identity_and_hashing() {
    let td = TestDir::new("identity");
    td.file("one.txt", b"1");
    td.file("two.txt", b"2");
    td.subdir("sub");

    // two independent handles to the same directory
    let mut ha = DirHandle::new(td.path()).unwrap();
    let mut hb = DirHandle::new(td.path()).unwrap();
    let mut va: Vec<EntryExt> = ha.iter().collect();
    let mut vb: Vec<EntryExt> = hb.iter().collect();
    va.sort();
    vb.sort();
    assert_eq!(va.len(), vb.len());

    for (a, b) in va.iter().zip(vb.iter()) {
        assert_eq!(a.name_as_bytes(), b.name_as_bytes());
        // std Hash covers (name, ino) and excludes the dirfd, so the same
        // entry hashes identically across handles and across reads — and
        // never depends on uninitialized dirent bytes
        assert_eq!(siphash(a), siphash(b), "hash must be stable across handles");
        // Eq includes the parent dirfd: same file via different handles
        // is deliberately not eq
        assert_ne!(a, b, "different dirfd implies not equal");
        // Ord is consistent with Eq (tie-breaks on ino + dirfd)
        assert_ne!(a.cmp(b), std::cmp::Ordering::Equal);
        // identity within one handle
        assert_eq!(a, &a.clone());
        assert_eq!(a.cmp(&a.clone()), std::cmp::Ordering::Equal);
        assert_eq!(siphash(a), siphash(&a.clone()));
    }
}

/* ############################ STATE TRACKING ############################# */

#[test]
fn state_tracking_lifecycle() {
    let td = TestDir::new("state");
    td.file("f1.txt", b"1");
    td.subdir("d1");

    let mut h = DirHandle::new(td.path()).unwrap();

    // state_current() must not touch the stored state
    let current: DirectoryState = h.state_current().unwrap();
    assert_ne!(h.state(), &current, "stored state must remain uninitialized");
    assert_eq!(h.state(), &DirectoryState::default());
    assert!(!h.state().is_populated());
    assert!(h.state().when().is_none());

    // the snapshot's fields are readable
    assert!(current.is_populated());
    assert!(current.when().is_some());
    assert_eq!((current.dirs(), current.files()), (1, 1));
    assert_eq!(current.hash_all(), current.hash_dirs().rotate_left(32) ^ current.hash_files());
    assert_ne!(current.hash_dirs(), current.hash_files());

    // the first complete pass populates the stored state lazily, and the
    // in-iterator hashing path must agree with directory_state()
    h.iter().for_each(|_| {});
    assert_eq!(h.state(), &current, "both hashing paths must agree");

    // baseline + change detection
    let mut h2 = DirHandle::new(td.path()).unwrap();
    assert!(!h2.state_changed().unwrap(), "first call establishes baseline");
    assert!(!h2.state_changed().unwrap(), "no change yet");

    let before: DirectoryState = h2.state().clone();
    td.file("f2.txt", b"2");
    // StateChange is Copy + Eq: comparable without a match
    let change: StateChange = before.change(&h2.state_current().unwrap());
    assert_eq!(change, StateChange::FileNum(1));
    assert!(!change.is_same());
    assert_eq!(before.change(&before), StateChange::Unchanged);
    assert!(h2.state_changed().unwrap(), "added file must be detected");

    td.subdir("d2");
    let current: DirectoryState = h2.state_current().unwrap();
    match h2.state().change(&current) {
        StateChange::DirNum(d) => assert_eq!(d, 1),
        c => panic!("expected DirNum(1), got {c:?}"),
    }
    assert!(h2.state_changed().unwrap(), "added dir must be detected");

    // rename: same counts, different entry hash
    fs::rename(td.path().join("f2.txt"), td.path().join("f2-renamed.txt")).unwrap();
    let current: DirectoryState = h2.state_current().unwrap();
    match h2.state().change(&current) {
        StateChange::FileHash => {}
        c => panic!("expected FileHash, got {c:?}"),
    }
    assert!(h2.state_changed().unwrap(), "rename must be detected");
    assert!(!h2.state_changed().unwrap(), "stable after update");

    // early-dropped iterator must not finalize state
    let mut h3 = DirHandle::new(td.path()).unwrap();
    {
        let mut it = h3.iter();
        let _ = it.next();
    }
    assert_eq!(h3.state(), &DirectoryState::default(), "no partial finalize");
}

#[test]
fn state_changed_fast_lifecycle() {
    let td = TestDir::new("state-fast");
    td.file("f1.txt", b"1");

    let mut h = DirHandle::new(td.path()).unwrap();
    assert!(!h.state_changed_fast().unwrap(), "first call = baseline");
    assert!(!h.state_changed_fast().unwrap(), "no change");

    td.file("f2.txt", b"2");
    assert!(h.state_changed_fast().unwrap(), "added file must be detected");
    assert!(!h.state_changed_fast().unwrap(), "stable again");

    // backdating the directory mtime does NOT defeat the pre-check,
    // because utimensat bumps ctime (which the pre-check also considers)
    td.file("f3.txt", b"3");
    let c_path: CString = CString::new(td.path().as_os_str().as_bytes()).unwrap();
    let past = libc::timespec { tv_sec: 1_000_000, tv_nsec: 0 };
    let times: [libc::timespec; 2] = [past, past];
    let rc: i32 =
        unsafe { libc::utimensat(libc::AT_FDCWD, c_path.as_ptr(), times.as_ptr(), 0) };
    assert_eq!(rc, 0, "utimensat failed");
    // (what the ctime half of the stamp is for has a unit test of its own:
    // here the mtime differs from the stamped one whatever the ctime says)
    assert!(h.state_changed_fast().unwrap(), "a backdated mtime is a moved stamp");
}

#[test]
fn state_when_is_stamped_at_pass_start() {
    /*
    Regression: `when` used to be stamped at the *end* of a pass. A change
    landing early in a pass longer than MTIME_SLACK_SECS then had an mtime
    "clearly older" than the baseline, so `state_changed_fast()` reported
    unchanged forever, even though the listing had never seen the entry.
    */
    let td = TestDir::new("state-when");
    for i in 0..5 {
        td.file(&format!("f{i}"), b"x");
    }

    let mut h = DirHandle::new(td.path()).unwrap();
    {
        // lazy first pass: the first next() makes glibc slurp the whole
        // (small) directory into its buffer, so the file created below is
        // not seen by this pass
        let mut it = h.iter();
        let _ = it.next();
        td.file("late", b"x"); // dir mtime = now
        std::thread::sleep(std::time::Duration::from_millis(2500)); // > slack
        let n: usize = 1 + it.by_ref().count();
        assert_eq!(n, 5, "the late file must not have been listed");
    } // clean exhaustion finalizes the state
    assert_ne!(h.state(), &DirectoryState::default(), "state must be populated");
    // (that `when` is the pass start has a unit test of its own: the late
    // file moved the timestamps, so this holds wherever `when` is taken)
    assert!(h.state_changed_fast().unwrap(), "mid-pass change must be detected");
}

/* ########################## v0.4.1 ADDITIONS ############################# */

#[test]
fn open_dir_descends_and_stays_beneath() {
    let td = TestDir::new("open-dir");
    let sub: PathBuf = td.subdir("sub");
    fs::write(sub.join("inner.txt"), b"x").unwrap();
    td.file("plain.txt", b"p");
    // a symlink escaping the tree, one staying beneath, and a loop
    std::os::unix::fs::symlink("/", td.path().join("escape")).unwrap();
    std::os::unix::fs::symlink("sub", td.path().join("benign")).unwrap();
    std::os::unix::fs::symlink(".", td.path().join("loop")).unwrap();

    let mut h = DirHandle::new(td.path()).unwrap();
    let entries: Vec<EntryExt> = h.iter().collect();

    let by_name = |n: &[u8]| entries.iter().find(|e| e.name_as_bytes() == n).unwrap();

    // descend into a real subdir: no procfs, no path re-resolution
    let mut sub_h: DirHandle = by_name(b"sub").open_dir().expect("open_dir must work");
    let names: Vec<String> = sub_h.iter().map(|e| e.name()).collect();
    assert_eq!(names, ["inner.txt"]);
    assert!(has_cloexec(sub_h.as_raw_fd()), "open_dir fd must be CLOEXEC");

    // non-directories are rejected
    assert!(by_name(b"plain.txt").open_dir().is_err(), "ENOTDIR expected");

    /*
    symlinks are never followed - not only escaping ones (RESOLVE_BENEATH
    would stop those anyway) but in-tree ones too: following `loop -> .`
    reopened the parent itself, an endless recursion for a tree walker
    */
    for name in [&b"escape"[..], b"benign", b"loop"] {
        let err = by_name(name).open_dir().expect_err("symlinks must not be followed");
        assert_eq!(err.raw_os_error(), Some(libc::ENOTDIR), "{err}");
    }

    // read_link() hands out the raw target, relative or not, without resolving it
    for (name, target) in [(&b"escape"[..], &b"/"[..]), (b"benign", b"sub"), (b"loop", b".")] {
        assert_eq!(by_name(name).read_link().unwrap().as_bytes(), target);
    }
    let err = by_name(b"plain.txt").read_link().expect_err("not a symlink");
    assert_eq!(err.raw_os_error(), Some(libc::EINVAL), "{err}");
}

#[test]
fn open_at_by_name_and_from_path_fd() {
    let td = TestDir::new("open-at");
    let sub: PathBuf = td.subdir("sub");
    fs::create_dir(sub.join("inner")).unwrap();
    td.file("plain.txt", b"p");
    std::os::unix::fs::symlink("sub", td.path().join("benign")).unwrap();

    let h = DirHandle::new(td.path()).unwrap();
    let mut sub_h: DirHandle = DirHandle::open_at(&h, c"sub").expect("open_at must work");
    let names: Vec<String> = sub_h.iter().map(|e| e.name()).collect();
    assert_eq!(names, ["inner"]);
    assert!(has_cloexec(sub_h.as_raw_fd()), "open_at fd must be CLOEXEC");

    // the same rules as EntryExt::open_dir: no files, no symlinks
    for name in [c"plain.txt", c"benign"] {
        let err = DirHandle::open_at(&h, name).expect_err("ENOTDIR expected");
        assert_eq!(err.raw_os_error(), Some(libc::ENOTDIR), "{err}");
    }
    // several components resolve, but never through a symlink
    assert!(DirHandle::open_at(&h, c"sub/inner").is_ok());
    let err = DirHandle::open_at(&h, c"benign/inner").expect_err("ELOOP expected");
    assert_eq!(err.raw_os_error(), Some(libc::ELOOP), "{err}");

    // an O_PATH fd outlives the handle and serves as a dirfd, but is no stream
    let path_fd: OwnedFd = h.path_fd().unwrap();
    assert!(has_cloexec(path_fd.as_raw_fd()), "path_fd must be CLOEXEC");
    // and one from the fd alone, while the handle's entries still borrow the handle
    let mut listed = DirHandle::new(td.path()).unwrap();
    let raw: i32 = listed.as_raw_fd();
    let entries: Vec<EntryExt> = listed.iter_untracked().collect();
    let from_fd: OwnedFd = path_fd_at(unsafe { BorrowedFd::borrow_raw(raw) }, c".").unwrap();
    assert_eq!(entries.len(), 3);
    assert!(DirHandle::open_at(&from_fd, c"sub").is_ok());
    // of an entry: a directory, never a symlink or a file
    assert!(DirHandle::open_at(path_fd_at(&from_fd, c"sub").unwrap(), c"inner").is_ok());
    for name in [c"benign", c"plain.txt"] {
        let err = path_fd_at(&from_fd, name).expect_err("ENOTDIR expected");
        assert_eq!(err.raw_os_error(), Some(libc::ENOTDIR), "{err}");
    }
    drop(h);
    assert!(DirHandle::open_at(&path_fd, c"sub").is_ok());
    let err = DirHandle::from_fd(path_fd).expect_err("EBADF expected");
    assert_eq!(err.raw_os_error(), Some(libc::EBADF), "{err}");

    // by path, for a root the caller names: a symlink to a directory is followed, a file is none
    let by_path: OwnedFd = path_fd_of(td.path()).unwrap();
    assert!(has_cloexec(by_path.as_raw_fd()), "path_fd_of must be CLOEXEC");
    assert!(DirHandle::open_at(&by_path, c"sub").is_ok());
    assert!(DirHandle::open_at(path_fd_of(&td.path().join("benign")).unwrap(), c"inner").is_ok());
    let err = path_fd_of(&td.path().join("plain.txt")).expect_err("ENOTDIR expected");
    assert_eq!(err.raw_os_error(), Some(libc::ENOTDIR), "{err}");
    // and a mode says what it is of
    let type_of = |name: &str| EntryType::from_mode(fs::symlink_metadata(td.path().join(name)).unwrap().mode());
    assert!(type_of("sub").is_dir() && type_of("benign").is_symlink() && type_of("plain.txt").is_file());
    assert!(!type_of("sub").is_file());
}

#[test]
fn read_nofollow_and_open_regular() {
    let td = TestDir::new("read-nofollow");
    let sub: PathBuf = td.subdir("sub");
    fs::write(sub.join("inner.txt"), b"inner").unwrap();
    td.file("plain.txt", b"plain");
    std::os::unix::fs::symlink("sub/inner.txt", td.path().join("benign")).unwrap();
    std::os::unix::fs::symlink("/etc/hostname", td.path().join("escape")).unwrap();
    let c_fifo: CString = CString::new(td.path().join("pipe").as_os_str().as_bytes()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o644) }, 0);

    let mut h = DirHandle::new(td.path()).unwrap();
    let entries: Vec<EntryExt> = h.iter_untracked().collect();
    let by_name = |n: &[u8]| entries.iter().find(|e| e.name_as_bytes() == n).unwrap();

    // read() follows a symlink staying beneath, read_nofollow() never does
    let mut content: String = String::new();
    by_name(b"benign").read().unwrap().read_to_string(&mut content).unwrap();
    assert_eq!(content, "inner");
    for name in [&b"benign"[..], b"escape"] {
        let err = by_name(name).read_nofollow().expect_err("ELOOP expected");
        assert_eq!(err.raw_os_error(), Some(libc::ELOOP), "{err}");
    }
    let err = by_name(b"escape").read().expect_err("EXDEV expected");
    assert_eq!(err.raw_os_error(), Some(libc::EXDEV), "{err}");

    // a FIFO opens without waiting for a writer, but is no regular file
    let t0 = std::time::Instant::now();
    assert!(by_name(b"pipe").read_nofollow().is_ok());
    let err = by_name(b"pipe").open_regular().expect_err("not a regular file");
    assert_eq!(err.kind(), ErrorKind::InvalidInput, "{err}");
    assert!(t0.elapsed().as_secs() < 1, "FIFO open must not block");
    // neither is a directory
    let err = by_name(b"sub").open_regular().expect_err("not a regular file");
    assert_eq!(err.kind(), ErrorKind::InvalidInput, "{err}");

    // a regular file comes with the stat of what was opened, cached on the entry
    let plain: &EntryExt = by_name(b"plain.txt");
    assert!(!plain.is_statted());
    let (mut file, st) = plain.open_regular().unwrap();
    assert_eq!(st.st_size, 5);
    assert_eq!(st.st_ino, plain.ino());
    assert!(plain.is_statted());
    assert_eq!(plain.len(), 5);
    content.clear();
    file.read_to_string(&mut content).unwrap();
    assert_eq!(content, "plain");

    // and the same by dirfd and name, for an entry no longer at hand
    let (_, st) = open_regular_at(&h, c"sub/inner.txt").unwrap();
    assert_eq!(st.st_size, 5);
}

#[test]
fn open_beneath_resolves_past_path_max() {
    let td = TestDir::new("open-beneath");
    fs::create_dir_all(td.path().join("a/b/c")).unwrap();
    td.file("a/b/c/leaf.txt", b"x");
    std::os::unix::fs::symlink("b", td.path().join("a/link")).unwrap();

    let root = DirHandle::new(td.path()).unwrap();
    let mut c = DirHandle::open_beneath(&root, Path::new("a/b/c")).unwrap();
    let names: Vec<String> = c.iter().map(|e| e.name()).collect();
    assert_eq!(names, ["leaf.txt"]);
    // `.` and empty components are skipped; nothing left means the directory itself
    assert!(DirHandle::open_beneath(&root, Path::new("./a//b/")).is_ok());
    let mut itself = DirHandle::open_beneath(&root, Path::new("")).unwrap();
    assert_eq!(itself.iter().count(), 1);

    let err = DirHandle::open_beneath(&root, Path::new("a/link/c")).expect_err("ELOOP expected");
    assert_eq!(err.raw_os_error(), Some(libc::ELOOP), "{err}");
    for rel in ["a/../a", "/tmp"] {
        let err = DirHandle::open_beneath(&root, Path::new(rel)).expect_err("rejected");
        assert_eq!(err.kind(), ErrorKind::InvalidInput, "{rel}: {err}");
    }

    // a chain of directories no single path can name
    let rel: PathBuf = mkdir_chain(&root, &"d".repeat(200), 30);
    assert!(rel.as_os_str().len() > libc::PATH_MAX as usize);
    let err = DirHandle::new(td.path().join(&rel)).expect_err("ENAMETOOLONG expected");
    assert_eq!(err.raw_os_error(), Some(libc::ENAMETOOLONG), "{err}");
    let mut deep = DirHandle::open_beneath(&root, &rel).expect("open past PATH_MAX");
    let names: Vec<String> = deep.iter().map(|e| e.name()).collect();
    assert_eq!(names, ["bottom"]);

    // the same resolution, ending in an O_PATH fd
    let deep_fd: OwnedFd = path_fd_beneath(&root, &rel).expect("O_PATH past PATH_MAX");
    assert!(DirHandle::open_at(&deep_fd, c"bottom").is_ok());
    assert!(path_fd_beneath(&root, Path::new("")).is_ok());
    let err = path_fd_beneath(&root, Path::new("a/link/c")).expect_err("ELOOP expected");
    assert_eq!(err.raw_os_error(), Some(libc::ELOOP), "{err}");
    let err = path_fd_beneath(&root, Path::new("a/link")).expect_err("ENOTDIR expected");
    assert_eq!(err.raw_os_error(), Some(libc::ENOTDIR), "{err}");
    let err = path_fd_beneath(&root, Path::new("a/../a")).expect_err("rejected");
    assert_eq!(err.kind(), ErrorKind::InvalidInput, "{err}");
}

#[test]
fn from_fd_and_dir_stat() {
    let td = TestDir::new("from-fd");
    td.file("f.txt", b"x");

    // a directory fd from the std File API works
    let owned: OwnedFd = fs::File::open(td.path()).unwrap().into();
    let mut h = DirHandle::from_fd(owned).unwrap();
    assert_eq!(h.iter().count(), 1);

    // an fd that was read to its end before lists from the start all the same
    td.file("g.txt", b"x");
    let read: fs::File = fs::File::open(td.path()).unwrap();
    let mut buf: [u8; 4096] = [0; 4096];
    while unsafe { libc::syscall(libc::SYS_getdents64, read.as_raw_fd(), buf.as_mut_ptr(), buf.len()) } > 0 {}
    let mut used = DirHandle::from_fd(read.into()).unwrap();
    assert_eq!(used.iter().count(), 2, "the first pass must be the whole directory");
    assert_eq!((used.state().dirs(), used.state().files()), (0, 2));
    assert!(!used.state_changed().unwrap(), "and its state the directory's");
    fs::remove_file(td.path().join("g.txt")).unwrap();

    // a non-directory fd is rejected - and closed, not leaked
    let file: PathBuf = td.path().join("f.txt");
    let file_fd: OwnedFd = fs::File::open(&file).unwrap().into();
    let raw: i32 = file_fd.as_raw_fd();
    let err = DirHandle::from_fd(file_fd).expect_err("ENOTDIR expected");
    assert_eq!(err.raw_os_error(), Some(libc::ENOTDIR), "{err}");
    assert!(!fd_refers_to(raw, &file), "rejected fd must be closed");

    // so is an O_PATH fd, which passes the type check but cannot be listed
    let c_path: CString = CString::new(td.path().as_os_str().as_bytes()).unwrap();
    let raw: i32 =
        unsafe { libc::open(c_path.as_ptr(), libc::O_PATH | libc::O_DIRECTORY | libc::O_CLOEXEC) };
    assert!(raw >= 0, "O_PATH open failed");
    let err = DirHandle::from_fd(unsafe { OwnedFd::from_raw_fd(raw) }).expect_err("EBADF expected");
    assert_eq!(err.raw_os_error(), Some(libc::EBADF), "{err}");
    assert!(!fd_refers_to(raw, td.path()), "rejected O_PATH fd must be closed");

    // stat/mtime of the directory itself
    let st: libc::stat = h.stat().unwrap();
    assert_eq!(st.st_mode & libc::S_IFMT, libc::S_IFDIR);
    let mtime: f64 = h.mtime().unwrap().get();
    assert!(mtime > 1.5e9 && mtime < 4.0e9, "sane dir mtime: {mtime}");
}

#[test]
fn try_clone_and_lookup() {
    let td = TestDir::new("clone-lookup");
    td.file("plain.txt", b"12345");
    td.subdir("sub");
    std::os::unix::fs::symlink("plain.txt", td.path().join("link")).unwrap();

    let mut h = DirHandle::new(td.path()).unwrap();
    // an independent handle: its own fd and stream position, its own state
    let mut twin: DirHandle = h.try_clone().unwrap();
    assert_ne!(twin.as_raw_fd(), h.as_raw_fd());
    assert_eq!(twin.path().unwrap(), h.path().unwrap());
    let mut it = h.iter();
    let _ = it.next();
    assert_eq!(twin.iter().count(), 3, "the twin's stream starts at the beginning");
    assert_eq!(it.count(), 2, "the original's position is untouched");
    assert_eq!(h.state(), twin.state(), "both passes snapshot the same directory");

    // one entry by name, without a listing: statted, typed, never followed
    let e: EntryExt = h.lookup("plain.txt").unwrap();
    assert_eq!(e.name_as_bytes(), b"plain.txt");
    assert!(e.is_statted(), "the lookup's fstatat must fill the cache");
    assert!(e.is_file());
    assert_eq!(e.len(), 5);
    assert_eq!(e.ino(), fs::metadata(td.path().join("plain.txt")).unwrap().ino());
    assert!(h.lookup(c"sub").unwrap().is_dir());
    assert_eq!(h.lookup(c"sub").unwrap().open_dir().unwrap().iter().count(), 0);
    assert!(h.lookup(&b"link"[..]).unwrap().is_symlink(), "symlinks are not followed");
    assert_eq!(h.lookup("missing").unwrap_err().kind(), ErrorKind::NotFound);
    for bad in ["", ".", "..", "sub/inner", "a/"] {
        assert_eq!(h.lookup(bad).unwrap_err().kind(), ErrorKind::InvalidInput, "{bad:?}");
    }
    // the same identity as the listed entry (but for a mount point: see lookup())
    let listed: EntryExt = twin.iter().find(|l| l.name_as_bytes() == b"plain.txt").unwrap();
    assert_eq!((listed.ino(), listed.file_type()), (e.ino(), e.file_type()));
    assert_eq!(listed.typenum(), e.typenum());
}

#[test]
fn detached_entries_outlive_the_handle() {
    let td = TestDir::new("detach");
    td.file("b.txt", b"bb");
    td.file("a.txt", b"a");
    td.subdir("sub");

    // the listing survives the handle: an owned, sortable, sendable Vec
    let (owned, path_fd): (Vec<EntryOwned>, OwnedFd) = {
        let mut h = DirHandle::new(td.path()).unwrap();
        let v: Vec<EntryOwned> = h.iter_stat().map(EntryExt::into_detached).collect();
        (v, h.path_fd().unwrap())
    };
    fn assert_send_sync<T: Send + Sync + 'static>(_: &T) {}
    assert_send_sync(&owned);
    let mut sorted: Vec<EntryOwned> = owned.clone();
    sorted.sort();
    let names: Vec<String> = sorted.iter().map(EntryOwned::name).collect();
    assert_eq!(names, ["a.txt", "b.txt", "sub"]);
    assert_eq!(sorted.iter().filter(|e| e.is_dir()).count(), 1);
    let b: &EntryOwned = sorted.iter().find(|e| e.name_as_bytes() == b"b.txt").unwrap();
    assert!(b.is_statted(), "iter_stat's stat travels with the entry");
    assert_eq!(b.len(), 2);
    assert_eq!(b.path_in(td.path()), td.path().join("b.txt"));
    assert_eq!(b.file_name_os().as_bytes(), b"b.txt");

    // in another thread, and attached to a directory fd again for an open
    let moved: EntryOwned = b.clone();
    let len: u64 = std::thread::spawn(move || {
        let e: EntryExt = moved.attach(path_fd.as_fd());
        let (_, st) = e.open_regular().unwrap();
        st.st_size as u64
    })
    .join()
    .unwrap();
    assert_eq!(len, 2);
}

#[test]
fn mutations_beneath_a_handle() {
    let td = TestDir::new("mutate");
    td.file("f.txt", b"f");
    td.file("g.txt", b"g");
    let sub: PathBuf = td.subdir("sub");
    std::os::unix::fs::symlink("sub", td.path().join("link")).unwrap();

    let mut h = DirHandle::new(td.path()).unwrap();
    assert!(!h.state_changed().unwrap(), "baseline");
    let mode: Mode = Mode::from_bits_truncate(0o755);

    // mkdir: once
    h.mkdir("made", mode).unwrap();
    assert!(td.path().join("made").is_dir());
    assert_eq!(h.mkdir("made", mode).unwrap_err().kind(), ErrorKind::AlreadyExists);
    assert_eq!(h.mkdir("link", mode).unwrap_err().kind(), ErrorKind::AlreadyExists, "a symlink is an entry");

    // the kinds are checked by the kernel, whatever the caller asked for
    assert_eq!(h.rmdir("f.txt").unwrap_err().raw_os_error(), Some(libc::ENOTDIR));
    assert_eq!(h.unlink("made").unwrap_err().raw_os_error(), Some(libc::EISDIR));
    assert_eq!(h.rmdir("link").unwrap_err().raw_os_error(), Some(libc::ENOTDIR), "a symlink to a dir is no dir");
    fs::write(sub.join("inner"), b"i").unwrap();
    assert_eq!(h.rmdir("sub").unwrap_err().raw_os_error(), Some(libc::ENOTEMPTY));

    // remove(): the entry itself, by its kind - the symlink goes, its target stays
    h.lookup("link").unwrap().remove().unwrap();
    assert!(sub.is_dir());
    assert!(!td.path().join("link").symlink_metadata().is_ok());
    h.lookup("made").unwrap().remove().unwrap();
    assert!(!td.path().join("made").exists());
    h.lookup("f.txt").unwrap().remove().unwrap();
    assert_eq!(h.lookup("f.txt").unwrap_err().kind(), ErrorKind::NotFound);

    // rename in place, no-replace, into another directory, exchange
    h.rename("g.txt", &h, "h.txt", RenameFlags::empty()).unwrap();
    assert!(td.path().join("h.txt").is_file());
    td.file("i.txt", b"i");
    let err = h.rename("i.txt", &h, "h.txt", RenameFlags::RENAME_NOREPLACE).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(libc::EEXIST), "{err}");
    let sub_h = DirHandle::new(&sub).unwrap();
    h.lookup("i.txt").unwrap().rename_to(&sub_h, "moved.txt", RenameFlags::RENAME_NOREPLACE).unwrap();
    assert!(sub.join("moved.txt").is_file());
    assert!(!td.path().join("i.txt").exists());
    h.rename("h.txt", &sub_h, "inner", RenameFlags::RENAME_EXCHANGE).unwrap();
    assert_eq!(fs::read(td.path().join("h.txt")).unwrap(), b"i", "swapped");
    assert_eq!(fs::read(sub.join("inner")).unwrap(), b"g");

    // only single entry names, never paths: nothing but the entry is resolved
    for bad in ["", ".", "..", "sub/inner", "x/"] {
        assert_eq!(h.mkdir(bad, mode).unwrap_err().kind(), ErrorKind::InvalidInput, "{bad:?}");
        assert_eq!(h.unlink(bad).unwrap_err().kind(), ErrorKind::InvalidInput, "{bad:?}");
        assert_eq!(h.rmdir(bad).unwrap_err().kind(), ErrorKind::InvalidInput, "{bad:?}");
        assert_eq!(h.rename(bad, &h, "x", RenameFlags::empty()).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(h.rename("h.txt", &h, bad, RenameFlags::empty()).unwrap_err().kind(), ErrorKind::InvalidInput);
    }
    assert!(td.path().join("h.txt").is_file(), "nothing was renamed by the rejected calls");

    // the free functions take any directory fd, an O_PATH one included
    let path_fd: OwnedFd = h.path_fd().unwrap();
    mkdir_at(&path_fd, "d2", mode).unwrap();
    rename_at(&path_fd, "d2", &path_fd, "d3", RenameFlags::empty()).unwrap();
    rmdir_at(&path_fd, "d3").unwrap();
    unlink_at(&path_fd, "h.txt").unwrap();
    assert!(!td.path().join("h.txt").exists());

    // the stored state knows nothing of all this until asked
    assert!(h.state_changed().unwrap());
    assert!(!h.state_changed().unwrap());
}

#[test]
fn entry_stat_accessors() {
    let td = TestDir::new("accessors");
    td.file("full.txt", b"some bytes");
    td.file("empty.txt", b"");

    let mut h = DirHandle::new(td.path()).unwrap();
    for e in h.iter() {
        match e.name_as_bytes() {
            b"full.txt" => {
                assert!(!e.is_empty());
                assert_eq!(e.len(), 10);
            }
            b"empty.txt" => {
                assert!(e.is_empty());
                assert_eq!(e.len(), 0);
            }
            other => panic!("unexpected entry {other:?}"),
        }
        assert_eq!(e.uid().unwrap(), unsafe { libc::getuid() });
        assert_eq!(e.gid().unwrap(), unsafe { libc::getgid() });
        assert_eq!(e.nlink().unwrap(), 1);
        // the by-reference view is the same cached stat the copy comes from
        let by_ref: &libc::stat = e.stat_ref().unwrap();
        assert_eq!((by_ref.st_ino, by_ref.st_size), (e.ino(), e.len() as i64));
        assert!(std::ptr::eq(by_ref, e.stat_ref().unwrap()), "stat_ref must not re-stat");
        // the entry is on the same device as its directory
        assert_eq!(e.dev().unwrap(), fs::metadata(td.path()).unwrap().dev());
        // name views and the procfs-free path agree with path()
        assert_eq!(e.file_name_os().as_bytes(), e.name_as_bytes());
        assert_eq!(e.path_in(td.path()), td.path().join(e.file_name_os()));
        assert_eq!(e.path_in(&td.path().canonicalize().unwrap()), e.path().unwrap());
        for t in [e.mtime(), e.atime(), e.ctime()] {
            let secs: f64 = t.unwrap().get();
            assert!(secs > 1.5e9 && secs < 4.0e9, "sane timestamp: {secs}");
        }
    }
}

#[test]
fn statx_and_birth_time() {
    let td = TestDir::new("statx");
    td.file("plain.txt", b"ten bytes!");
    std::os::unix::fs::symlink("plain.txt", td.path().join("link")).unwrap();
    let c_fifo: CString = CString::new(td.path().join("pipe").as_os_str().as_bytes()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o644) }, 0);
    let meta = fs::metadata(td.path().join("plain.txt")).unwrap();
    /*
    what std says the birth time is: statx too, so the two must agree,
    absence included - on glibc only, std on musl has no statx and never a
    birth time, so nothing to compare against there
    */
    let std_btime: bool = cfg!(target_env = "gnu");
    let created: Option<(i64, i64)> = meta
        .created()
        .ok()
        .map(|t| t.duration_since(std::time::UNIX_EPOCH).unwrap())
        .map(|d| (d.as_secs() as i64, i64::from(d.subsec_nanos())));

    let mut h = DirHandle::new(td.path()).unwrap();
    // the directory itself
    let st: libc::statx = h.statx(STATX_WITH_BTIME).unwrap();
    assert_eq!(libc::mode_t::from(st.stx_mode) & libc::S_IFMT, libc::S_IFDIR);
    assert_eq!(st.stx_ino, fs::metadata(td.path()).unwrap().ino());

    // by name: the file, and the symlink itself (never followed)
    let st: libc::statx = statx_at(&h, c"plain.txt", STATX_WITH_BTIME).unwrap();
    assert_eq!((st.stx_size, st.stx_ino), (10, meta.ino()));
    assert_eq!((st.stx_mtime.tv_sec, i64::from(st.stx_mtime.tv_nsec)), (meta.mtime(), meta.mtime_nsec()));
    if std_btime {
        assert_eq!(birth_time(&st), created);
    }
    let st: libc::statx = statx_at(&h, c"link", libc::STATX_TYPE).unwrap();
    assert_eq!(libc::mode_t::from(st.stx_mode) & libc::S_IFMT, libc::S_IFLNK);
    // the kernel may fill more than asked, so only the mask says what is there
    let mut unmasked: libc::statx = st;
    unmasked.stx_mask &= !libc::STATX_BTIME;
    assert_eq!(birth_time(&unmasked), None, "not reported, so not given");
    let err = statx_at(&h, c"missing", STATX_WITH_BTIME).expect_err("ENOENT expected");
    assert_eq!(err.raw_os_error(), Some(libc::ENOENT), "{err}");
    // a name, not a path: nothing outside the directory, no symlink on the way
    fs::create_dir(td.path().join("sub")).unwrap();
    std::os::unix::fs::symlink(".", td.path().join("here")).unwrap();
    let sub = DirHandle::open_at(&h, c"sub").unwrap();
    for path in ["/proc/self/status", "../plain.txt", "here/plain.txt", ".", "..", ""] {
        let err = statx_at(&sub, path, libc::STATX_TYPE).expect_err(path);
        assert_eq!(err.kind(), ErrorKind::InvalidInput, "{path:?}: {err}");
        let err = statx_at(&h, path, libc::STATX_TYPE).expect_err(path);
        assert_eq!(err.kind(), ErrorKind::InvalidInput, "{path:?}: {err}");
    }
    drop(sub);
    fs::remove_dir(td.path().join("sub")).unwrap();
    fs::remove_file(td.path().join("here")).unwrap();

    // of an open file, and the open-and-statx in one
    let (file, st) = open_regular_statx_at(&h, c"plain.txt", STATX_WITH_BTIME).unwrap();
    assert_eq!(st.stx_size, 10);
    assert_eq!(fstatx(&file, libc::STATX_SIZE).unwrap().stx_size, 10);
    for name in [c"link", c"pipe"] {
        let err = open_regular_statx_at(&h, name, 0).expect_err("no symlink, no FIFO");
        assert!(err.raw_os_error() == Some(libc::ELOOP) || err.kind() == ErrorKind::InvalidInput, "{err}");
    }

    // through the entry
    let entries: Vec<EntryExt> = h.iter_untracked().collect();
    let plain: &EntryExt = entries.iter().find(|e| e.name_as_bytes() == b"plain.txt").unwrap();
    assert_eq!(plain.statx(libc::STATX_SIZE).unwrap().stx_size, 10);
    assert!(!plain.is_statted(), "statx() does not fill the stat cache");
    if std_btime {
        assert_eq!(plain.btime().map(|t| t.get().floor() as i64), created.map(|(secs, _)| secs));
    }
    assert_eq!(plain.open_regular_statx(STATX_WITH_BTIME).unwrap().1.stx_size, 10);
    assert!(!plain.is_statted(), "open_regular_statx() does not either");
}

#[test]
fn read_through_a_dotdot_link_survives_renames_elsewhere() {
    /*
    `RESOLVE_BENEATH` answers EAGAIN when a `..` is walked while anything
    is renamed anywhere: `read()` of a link whose target holds one must
    not fail for that.
    */
    let td = TestDir::new("eagain");
    td.subdir("sub");
    td.file("file", b"x");
    std::os::unix::fs::symlink("sub/../file", td.path().join("link")).unwrap();
    let busy: PathBuf = td.subdir("busy");
    fs::write(busy.join("a"), b"x").unwrap();

    let stop = std::sync::atomic::AtomicBool::new(false);
    let mut h = DirHandle::new(td.path()).unwrap();
    let entries: Vec<EntryExt> = h.iter_untracked().collect();
    let link: &EntryExt = entries.iter().find(|e| e.name_as_bytes() == b"link").unwrap();
    std::thread::scope(|s| {
        s.spawn(|| {
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                fs::rename(busy.join("a"), busy.join("b")).unwrap();
                fs::rename(busy.join("b"), busy.join("a")).unwrap();
            }
        });
        let until = std::time::Instant::now() + std::time::Duration::from_millis(400);
        let mut failed: Option<std::io::Error> = None;
        while failed.is_none() && std::time::Instant::now() < until {
            failed = link.read().err();
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(failed.is_none(), "read() through `sub/../file`: {failed:?}");
    });
}

/* ############################ OPEN HANDLES ############################### */

#[test]
fn open_handles_pool() {
    let td = TestDir::new("pool");
    td.file("f.txt", b"x");
    let sub: PathBuf = td.subdir("sub");

    let pool = OpenHandles::new();
    let fd_a: i32 = {
        let mut a = pool.open(td.path()).unwrap();
        assert_eq!(a.iter().count(), 2);
        a.as_raw_fd()
    }; // checkout dropped: handle stays in the pool
    assert_eq!(pool.len(), 1);
    assert!(pool.contains(fd_a));

    // re-checkout and explicitly close: removed from pool, fd released
    let again = pool.get(fd_a).expect("handle must still be in the pool");
    again.close();
    assert!(!pool.contains(fd_a));
    assert_eq!(pool.len(), 0);

    // multiple handles + for_each
    let fd_1: i32 = pool.open(td.path()).unwrap().as_raw_fd();
    let _fd_2: i32 = pool.open(&sub).unwrap().as_raw_fd();
    assert_eq!(pool.len(), 2);
    // a handle opened some other way joins the pool checked out
    let fd_3: i32 = {
        let mut c = pool.adopt(DirHandle::open_beneath(DirHandle::new(td.path()).unwrap(), Path::new("sub")).unwrap());
        assert_eq!(c.iter().count(), 0);
        c.as_raw_fd()
    };
    assert!(pool.contains(fd_3));
    pool.close(fd_3);
    let mut seen: usize = 0;
    pool.for_each(|_| seen += 1);
    assert_eq!(seen, 2);
    pool.close(fd_1);
    assert_eq!(pool.len(), 1);
    pool.close_all();
    assert_eq!(pool.len(), 0);
}

#[test]
fn open_handles_across_threads() {
    let td = TestDir::new("pool-threads");
    for i in 0..8 {
        let sub: PathBuf = td.subdir(&format!("sub{i}"));
        fs::write(sub.join("f.txt"), b"x").unwrap();
    }

    let pool = OpenHandles::new();
    std::thread::scope(|scope| {
        for i in 0..8 {
            let pool = &pool;
            let dir: PathBuf = td.path().join(format!("sub{i}"));
            scope.spawn(move || {
                let mut h = pool.open(&dir).unwrap();
                assert_eq!(h.iter().count(), 1);
                assert!(!h.state_changed().unwrap());
            });
        }
    });
    assert_eq!(pool.len(), 8);
    pool.close_all();
    assert_eq!(pool.len(), 0);
}
