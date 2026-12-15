# Directory iteration

`DirHandle` exposes four iteration entry points plus a low-level escape hatch. All of them filter out `.` and `..` and yield `EntryExt`.

Since 0.7.4 a handle is its fd and nothing else: the directory is read with `getdents64` by a `DirReader` that lives for one pass (see "The reader" below). There is no libc `DIR` stream and no `nix::dir::Dir` behind it any more. "`readdir`" in this document and in the API docs means that read.

Entries whose file type cannot be determined (`d_type` is `DT_UNKNOWN` and the `fstatat` fallback fails) are **yielded, not dropped** — their `file_type()` returns `None` and they classify as non-directories everywhere (lookahead heuristic, `entries()`, state counts/hashes). Dropping them would make a listable-but-unsearchable directory iterate as empty on filesystems that don't populate `d_type`.

On such `d_type`-less filesystems (some XFS configurations, NFS, FAT), note that plain `iter()` effectively degrades to `iter_stat()`: the dir-first heuristic and the type classification have to `fstatat` each entry once to decide. The result is cached per entry, but the cost is one syscall per entry either way.

## Public surface

- `iter()` — lookahead-buffered iterator that **preferentially** yields directory entries before others. Every pass starts at the beginning, so the handle can be iterated repeatedly.
- `iter_stat()` — same as `iter()`, but `stat()`s each entry eagerly before yielding.
- `iter_untracked()` — a plain pass (straight `readdir` order, see below) that also skips state tracking: no `DirectoryState` is computed, so no directory `fstat` and no per-entry digest. For scanners that collect or partition the entries themselves and never use the handle's state; the handle's `DirectoryState` is left as it was.
- `iter_sorted()` — materialises the entries in one `Vec`, moves the directories to the front in place (`partition_dirs_first`, public: a walker that collects entries itself and schedules subdirectories differently can use the same step), sorts each half alphabetically, and yields all directories first then all files. Returns a `DirHandleIterSorted` that owns the materialised entries as a plain `vec::IntoIter` (an `ExactSizeIterator`). It no longer goes through `entries_sorted()` plus an `append`, which copied every file entry a second time into another large allocation.
- `unsafe raw_iter()` — every record as an `EntryExt`, `.`/`..` included, in the kernel's order, as `Result<EntryExt, Errno>` items (`DirRawIter`); a read error is the last item. Marked `unsafe` as a speed bump only: it bypasses the dot filtering and the state tracking. `for_each()` is the closure form. (Up to 0.7.3 these handed out nix's `Peekable<Iter>` and `nix::dir::Entry`.)

`DirHandle::lookup(name)` builds a single `EntryExt` for a known name without a listing: one `fstatat`, which supplies the inode and type and fills the entry's stat cache. It takes `&self` and never touches the stream. Its inode is `st_ino`, a listed entry's is `d_ino`: on a mount point the two differ (the covered directory against the root of what is mounted), so there the looked-up entry neither equals the listed one nor digests like it.

There is also `try_entries(dirs, files)` / `try_entries_sorted()` for non-iterator access, returning `io::Result<(EntryVec, EntryVec)>`. (`entries()` / `entries_sorted()` are the same without the `Result` and are deprecated: see the error semantics below.) Since enhvec 0.6, `EnhVec` has its own `Drop`, and without the unstable `#[may_dangle]` that lets a `Vec` of borrowed elements die early, a returned pair keeps the handle mutably borrowed until it goes out of scope — shadowing does not end the borrow, an explicit `drop()` does. `iter_sorted()` converts to a `Vec` iterator, so it is not affected.

`try_entries()` and `try_entries_sorted()`, `iter_sorted()`, plus the internal `directory_state()` pass run `DirHandleIter` in **plain mode**: a straight pass with no lookahead buffer, since the result gets partitioned and usually sorted afterwards anyway. Plain mode keeps the `.`/`..` filtering, the sticky-error semantics and the lazy `DirectoryState` finalisation; only the dir-first reordering is skipped. `iter_untracked()` is plain mode with the finalisation switched off as well. The lookahead buffer is allocated on its first fill, so a plain pass never pays for the 64-entry (5 KiB) `VecDeque` it would not use - a tree walker runs one such pass per directory. `try_entries()` also pre-sizes its two vectors from the counts of the handle's established `DirectoryState`, when there is one: a hint only, since the directory may have changed since.

## Dir-first lookahead

`DirHandleIter` keeps a `BufDeque<EntryExt>` with capacity `LOOKAHEAD_BUFFER_SIZE = 64` (reserved on the first fill). Its `size_hint()` lower bound is the number of buffered entries, which are certain to be yielded; both iterators are `FusedIterator`, and `DirHandleIterSorted` is also `DoubleEndedIterator`. `BufDeque::push` routes directory entries to the front and everything else to the back. On `next()`:

1. If the buffer has any entry, `try_pop_dir` pops the front entry. Buffered directories always form a prefix of the queue (`push` is the only way in), so when the dir counter is non-zero the front entry *is* the first directory — O(1), no scan. The pop also reports whether the entry is a directory, so `next()` never re-derives that.
2. If the popped entry is a directory, return it.
3. Otherwise, try to peek the next raw entry. If `dirent.d_type` says it's a directory, push the file back into the buffer and return the directory. If `d_type` is `DT_UNKNOWN`, fetch one more entry to find out — push whichever loses back into the buffer.

The result is a **heuristic preference**, not a guarantee. Some filesystems never populate `d_type`, so the iterator may have to materialise the next entry to decide ordering. Calling code must not rely on strict dir-before-file ordering — for that, use `iter_sorted()`.

## Error semantics

A `readdir` error terminates the pass. Errors must **not** be skipped-and-continued: a persistently failing stream (`ESTALE` on NFS, `EIO` on a dying disk) would otherwise spin the skip loop forever, one failing syscall per iteration. The `DirReader` records the error as the way the pass ended, making it sticky: `done()` is answered from that record, and repeated calls return `None` without re-issuing syscalls. An error-terminated pass yields an incomplete listing, so `DirHandleIter` skips `DirectoryState` finalisation in that case (`when` stays `None`, a later clean pass computes it). `for_each` stops at the first error likewise, and returns it.

A listing that ends early must not pass for the directory, so every form that reads the whole directory inside one call says so in what it returns: `try_entries()` / `try_entries_sorted()` and `for_each()` as an `io::Result`, `iter_sorted()` through `DirHandleIterSorted::error()` (known before the first entry is yielded, since the directory has been read by then), as `iter()` does through `DirHandleIter::error()`. An accessor on the handle would not do for the collecting forms: the entries they return keep the handle mutably borrowed. The infallible `entries()` / `entries_sorted()` remain for callers that have them, deprecated: after an error they return what was read before it.

The integration test `readdir_error_ends_pass_without_finalizing` provokes a real `getdents64` failure by `dup2`-ing a regular file over the handle's fd. (Historical: up to 0.7.3 the listing went through nix, and nix 0.30 drove `readdir_r` while only checking for `-1`, so every error surfaced as a clean end of the listing and partial listings were finalised as the directory's state. That is where the test comes from.)

## The reader

`DirReader` is one pass over a directory fd: `getdents64` (the raw syscall: musl has no wrapper) into a 32 KiB buffer, and a cursor over the `linux_dirent64` records in it.

- **Syscalls.** An `open_at()`, a listing and the drop are `openat2`, `getdents64` twice (the second says there is no more) and `close`. Through `fdopendir` it was eight: glibc added an `fstat` and two `fcntl`s at the open, and nix's iterator an `lseek` (rewind) when it dropped.
- **The buffer belongs to the pass**, not to the handle: taken at the first read; given back at the end of the directory, on a read error, or when the reader drops. It comes from a spare one kept per thread (`SPARE_BUF`), so a walker listing one directory after another allocates once per thread, and an idle handle (a pooled one, say) holds no heap at all. glibc allocated `st_blksize` (32 KiB to 1 MiB) per open handle for as long as it was open.
- **Records are read in place.** `settle()` settles on the next record to hand out (reading more, passing over the dots when asked) and `record()` views it; that is the one-entry lookahead the dir-first heuristic needs, with nothing copied until an `EntryExt` is built from the record (`EntryExt::from_record`). nix allocated a `CString` per entry, which `EntryExt::new` copied and freed again.
- **Records are checked, not trusted.** Before a record is used its length is checked against the bytes read and its name is searched for the NUL that ends it (`record_name_len()`, eight bytes at a time). Everything after that is safe slicing; the syscall is the only `unsafe`. A record that fails the check ends the pass with `EIO`. The kernel builds these records itself for every filesystem, so this guards against the impossible, cheaply.
- **Types.** A record's `d_type` becomes nix's `Type` in `d_type_of()`; `DT_UNKNOWN`, and a value the kernel does not define, is `None`.

## Rewind semantics

The read position belongs to the fd. `DirHandle::moved` says that it may be off the start: the first read of every pass sets it, having first rewound (`lseek` to 0) if it was already set. So a handle that is listed once never rewinds, a second pass costs one `lseek`, and a pass that was dropped midway leaves nothing to clean up: the next one starts over. `from_fd()` sets the flag at construction, since an fd handed in may have been read before. (Up to 0.7.3 nix's `Iter` rewound in its `Drop`, after every pass.)

`DirectoryState` finalisation is stricter than rewinding: it only happens when a pass runs to clean exhaustion. Dropping the iterator early, or a `readdir` error ending the pass, skips the state update (`when` stays `None`), so a later complete pass computes it instead.

## Thread-safety

`DirHandle` is `Send` and `Sync` (asserted at compile time). Listing takes `&mut self`, because the read position is shared state of the open file description: two passes over one handle at once would each get part of the directory. Everything that takes `&self` works on the fd alone and does not touch the position. Keep it that way: a new method that reads or seeks takes `&mut self`. To list the same directory from two places, `try_clone()` reopens it as a second handle with its own fd and position (a `dup` would share the position). (Up to 0.7.3 a handle held libc's `DIR*` and was not `Sync`; `OpenHandles` had an `unsafe impl Sync` resting on the same rule.)
