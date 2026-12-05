use super::*;

#[cfg(test)]
mod parts_tests {
    use super::*;

    #[test]
    fn ranges_asked_ahead_hold_what_lies_in_one_of_them() {
        let all = [(10, 20), (12, 14), (30, 40), (15, 35), (50, 51)];
        let mut ahead = Ahead::new();
        ahead.set(all.to_vec());
        for first in 0..60 {
            for last in first + 1..62 {
                let slow = all.iter().any(|&(a, b)| a <= first && last <= b);
                assert_eq!(ahead.holds(first, last), slow, "{first}..{last}");
            }
        }
        assert!(!Ahead::new().holds(0, 1));
        assert_eq!(ahead.take().len(), all.len());
        assert!(ahead.ranges.is_empty() && !ahead.holds(10, 11));
    }

    #[test]
    fn the_parts_of_a_page_written_since_it_was_taken() {
        let mut j = Shard::new();
        assert_eq!(j.parts_since(7, 0), WHOLE);
        assert_eq!(j.note(7, WHOLE, 3), 0);
        // Parts 0 and 5 at 4, part 5 again at 6: at 2 the whole page is due.
        assert_eq!(j.note(7, 0b10_0001, 4), 3);
        assert_eq!(j.note(7, 0b10_0000, 6), 4);
        assert_eq!(j.parts_since(7, 2), WHOLE);
        assert_eq!(j.parts_since(7, 3), 0b10_0001);
        assert_eq!(j.parts_since(7, 4), 0b10_0000);
        assert_eq!(j.parts_since(7, 5), 0b10_0000);
        assert_eq!(j.parts_since(7, 6), 0);
        // Written whole: all of it, whoever took it before.
        assert_eq!(j.note(7, WHOLE, 8), 6);
        assert_eq!(j.parts_since(7, 7), WHOLE);
        // A page never written before: what was not named was never written.
        assert_eq!(j.note(9, 0b100, 9), 0);
        assert_eq!(j.parts_since(9, 5), 0b100);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// A range the table shows in part is known to have nothing new only if
    /// every table page of it is quiet and waits for nothing, every other
    /// block is known by its bit with nothing put in beside its guard, and no
    /// note or stamp is after the asking that took the range.
    #[test]
    fn ranges_of_table_pages_are_known_by_their_bits_alone() {
        let _one = one_test_at_a_time();
        // Far from any real memory. Pages 1 and 2 are the table's, 3 is not.
        let base = 0x7b40_0000_0000usize;
        let at = |k: usize| base + k * PAGE;
        crate::soft::title_memory_soft(at(1), 2 * PAGE, true);
        let known = |from: usize, to: usize, ranged| nothing_new_quick(at(from), at(to), ranged) == Some(true);
        let ranged = next_asking();
        // (Table pages that are known holes have this bit set too, and it
        // says nothing of what they show.)
        PUBLISHED.set(at(1) / BLOCK);
        PUBLISHED.set(at(2) / BLOCK);
        PUBLISHED.set(at(3) / BLOCK);
        assert!(!known(1, 2, ranged), "not quiet");
        crate::soft::note_quiet(at(1) / PAGE, || true);
        assert!(known(1, 2, ranged) && !known(1, 2, 0));
        assert!(!known(1, 3, ranged), "page 2 is not quiet");
        crate::soft::note_quiet(at(2) / PAGE, || true);
        assert!(known(1, 3, ranged) && known(1, 4, ranged), "and the block of no table's page is known");
        crate::soft::quiet_lost(&[at(2) / PAGE]);
        assert!(!known(1, 3, ranged), "not any more");
        crate::soft::note_quiet(at(2) / PAGE, || true);
        // Another block of the range.
        PUBLISHED.clear(at(3) / BLOCK);
        assert!(!known(1, 4, ranged) && known(1, 3, ranged));
        PUBLISHED.set(at(3) / BLOCK);
        BESIDE.set(at(3) / BLOCK);
        assert!(!known(1, 4, ranged), "put in beside its guard");
        BESIDE.clear(at(3) / BLOCK);
        assert!(known(1, 4, ranged));
        // A note and a stamp, each after the asking.
        let note = {
            let mut j = journal_mut();
            let now = next_asking();
            j.notes.note(at(3) / PAGE, WHOLE, now);
            now
        };
        assert!(!known(1, 4, ranged) && known(1, 4, note));
        crate::soft::stamp_now(&[at(1) / PAGE]);
        let stamped = next_asking();
        assert!(!known(1, 4, note) && known(1, 4, stamped));
        // A view of a table page is opened (no census of it here: told).
        crate::soft::view_opened(at(1), PAGE);
        assert!(!known(1, 2, stamped), "a view of it was opened");
        crate::soft::note_quiet(at(1) / PAGE, || true);
        assert!(!known(1, 2, stamped), "noted quiet again: it waits for a look at its views all the same");
        for k in 1..4 {
            PUBLISHED.clear(at(k) / BLOCK);
        }
        crate::soft::title_memory_soft(at(1), 2 * PAGE, false);
    }

    /// The quick bound of a range's notes is never below one of them, and a
    /// range too long for it is left to the walk.
    #[test]
    fn the_newest_bound_holds_every_note_of_its_range() {
        let _one = crate::watch::one_test_at_a_time();
        // Pages nothing else notes (other tests raise buckets anywhere: the
        // bound only goes up).
        let page = (0x7ff0_1234_0000usize / PAGE) | 3;
        let mut shard = Shard::new();
        let now = next_asking();
        shard.note(page, WHOLE, now);
        assert!(newest_in(page, page + 1).is_some_and(|n| n >= now));
        assert!(newest_in(page - 3, page + 40).is_some_and(|n| n >= now), "a range around it");
        assert_eq!(newest_in(page, page), Some(0), "nothing");
        assert_eq!(newest_in(page, page + (NEWEST_MOST << NEWEST_SHIFT) + 8), None, "too long");
        // A later note raises it again.
        let later = next_asking();
        shard.note(page + 1, 1, later);
        assert!(newest_in(page, page + 2).is_some_and(|n| n >= later));
    }

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        let _one = crate::watch::one_test_at_a_time();
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        // The journal may hold pages of another test's memory that was here.
        let (none, before) = writes(start, end, false).expect("watched");
        assert!(before.iter().all(|&(_, w)| w < none), "{before:?}");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        let new = |w: Vec<(usize, u64)>| w.into_iter().filter(|w| w.1 > none).collect::<Vec<_>>();
        assert_eq!(new(after), [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(new(again), [(p / PAGE + 1, now)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        let _one = crate::watch::one_test_at_a_time();
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // Before the view goes, as the runtime does: the address may be
        // another test's the moment it is free.
        title_memory_unmapping(view, 2 * BLOCK);
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
    }

    /// A placeholder of `blocks` blocks, each its own.
    fn placeholder(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder, split.
        unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            for block in 0..blocks - 1 {
                assert_ne!(
                    VirtualFree((p + block * BLOCK) as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
                    0
                );
            }
            p
        }
    }

    /// Private memory of `protect` in place of the placeholder of one block.
    fn private_at(at: usize, protect: u32) {
        use windows_sys::Win32::System::Memory::{MEM_REPLACE_PLACEHOLDER, VirtualAlloc2};
        // SAFETY: our placeholder.
        let got = unsafe {
            VirtualAlloc2(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                at as *const _,
                BLOCK,
                MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                protect,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(got as usize, at);
    }

    fn protection(at: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data the query fills in.
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(at as *const _, &mut info, size_of_val(&info));
            info.Protect
        }
    }

    /// A refresh between the opening of a kernel read's destination and the
    /// read itself leaves it open: the read lands, and is seen.
    #[test]
    fn a_refresh_leaves_open_what_the_kernel_is_writing() {
        let _one = crate::watch::one_test_at_a_time();
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        let pages = |block: usize| at / PAGE + block..at / PAGE + block + 1;
        assert!(writes(at, at + 2 * BLOCK, true).is_some());
        assert!(published(at, at + 2 * BLOCK) || !light());
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        file.rewind().unwrap();
        let writing = kernel_writing(at + 100, 13);
        // The refresh: the block being written is new to it every time, and
        // stays open; the other is as it was.
        for _ in 0..2 {
            assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
            let (now, found) = writes(at, at + BLOCK, true).expect("a view");
            assert!(found.contains(&(at / PAGE, now)));
            assert!(writable(at) && !writable(at + BLOCK));
            assert!(!published(at, at + BLOCK));
        }
        // SAFETY: 13 bytes of our view, nothing else refers to them.
        let into = unsafe { std::slice::from_raw_parts_mut((at + 100) as *mut u8, 13) };
        assert_eq!(file.read(into).expect("the kernel's write lands"), 13);
        assert_eq!(into, b"from the disk");
        drop(writing);
        // Seen by the next refresh, and guarded again.
        assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
        assert!(!writable(at));
        assert_eq!(guard(at, at + 2 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    /// A hole the kernel is to write is no known hole meanwhile, nor is one
    /// the runtime has begun to change; after that it is again.
    #[test]
    fn what_is_left_alone_is_no_known_hole() {
        let _one = crate::watch::one_test_at_a_time();
        let p = placeholder(3);
        let known = |block: usize| published(p + block * BLOCK, p + (block + 1) * BLOCK);
        let ask = || writes(p, p + 3 * BLOCK, true).expect("as a view");
        ask();
        let holes = known_holes();
        assert!((0..3).all(known) == holes);
        let writing = kernel_writing(p + BLOCK + 5, 100);
        for _ in 0..2 {
            assert!(known(0) == holes && !known(1) && known(2) == holes);
            let (now, written) = ask();
            assert!(written.contains(&(p / PAGE + 1, now)));
            assert!(written.iter().all(|w| w.0 == p / PAGE + 1 || w.1 < now));
        }
        assert!(!guards().held.contains(p / BLOCK + 1));
        drop(writing);
        ask();
        assert!((0..3).all(known) == holes);
        {
            let _changing = title_memory_remapping();
            title_memory_unmapping(p, BLOCK);
            ask();
            assert!(!known(0) && !guards().held.contains(p / BLOCK));
        }
        ask();
        assert!((0..3).all(known) == holes);
        title_memory_freed(p, BLOCK);
        assert!(!known(0) && !guards().held.contains(p / BLOCK));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A refresh during a change of mapping guards nothing the runtime has
    /// begun to unmap: no note of it stays behind.
    #[test]
    fn nothing_is_guarded_between_our_forgetting_it_and_its_unmapping() {
        let _one = crate::watch::one_test_at_a_time();
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of a block, mapped read-write.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        assert!(writes(at, at + BLOCK, true).is_some());
        let changing = title_memory_remapping();
        title_memory_unmapping(at, BLOCK);
        assert!(writes(at, at + BLOCK, true).is_some());
        {
            let g = guards();
            assert!(!g.protected.contains(at / BLOCK) && !g.clean.contains(at / BLOCK));
        }
        assert!(!published(at, at + BLOCK));
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
        drop(changing);
        assert!(!guards().left_alone(at / BLOCK));
    }

    /// Memory at an address where blocks were guarded or absent is not
    /// taken for them: code stays code, private memory is not guarded.
    #[test]
    fn other_memory_at_a_guarded_address_keeps_its_protection() {
        let _one = crate::watch::one_test_at_a_time();
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MapViewOfFile3, PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE, UnmapViewOfFile2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let p = placeholder(3);
        // SAFETY: a section's block in place of the first placeholder.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile3(
                section,
                GetCurrentProcess(),
                p as *const _,
                0,
                BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(view.Value as usize, p);
        // One block guarded, two absent.
        assert_eq!(guard(p, p + 3 * BLOCK).map(|w| w.len()), Some(3));
        // Not told of what comes: the view goes, code is there; and private
        // memory in the holes.
        // SAFETY: our view.
        assert_ne!(unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) }, 0);
        private_at(p, PAGE_EXECUTE_READ);
        private_at(p + BLOCK, PAGE_READWRITE);
        private_at(p + 2 * BLOCK, PAGE_EXECUTE_READWRITE);
        // (The runtime's allocations it tells of, or the holes stay known.)
        title_memory_allocated(p + BLOCK, 2 * BLOCK);
        let as_made = || {
            assert_eq!(protection(p), PAGE_EXECUTE_READ);
            assert_eq!(protection(p + BLOCK), PAGE_READWRITE);
            assert_eq!(protection(p + 2 * BLOCK), PAGE_EXECUTE_READWRITE);
        };
        let holes = [p / PAGE + 1, p / PAGE + 2];
        for _ in 0..2 {
            let written = guard(p, p + 3 * BLOCK).expect("as a view");
            assert!(holes.iter().all(|page| written.contains(page)), "copied every time");
            as_made();
            let g = guards();
            assert!(holes.iter().all(|&block| !g.held.contains(block) && !g.absent.contains(block)));
        }
        writing(p, BLOCK);
        as_made();
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our allocations.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// Memory the title frees leaves no note of its blocks, whether it names
    /// its length or the allocation.
    #[test]
    fn freed_memory_leaves_no_notes() {
        let _one = crate::watch::one_test_at_a_time();
        let p = placeholder(3);
        let noted = |block: usize| {
            let g = guards();
            let block = p / BLOCK + block;
            g.protected.contains(block) || g.clean.contains(block) || g.absent.contains(block)
        };
        assert!(guard(p, p + 3 * BLOCK).is_some());
        assert!(noted(0) && noted(1) && noted(2));
        // The middle allocation.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(0) && !noted(1) && noted(2));
        title_memory_freed(p, BLOCK);
        assert!(!noted(0) && noted(2));
        // Nothing noted there: nothing to do, and nothing beside it.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(2));
        title_memory_freed(p + 2 * BLOCK, 0);
        assert!(!noted(2));
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A write between another thread's asking about a range and the second
    /// part of a submission's one asking is later than what that thread
    /// copied.
    #[test]
    fn the_rest_of_the_one_asking_has_a_number_of_its_own() {
        let _one = crate::watch::one_test_at_a_time();
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        // One range: `ask_ahead` leaves it.
        let ranges = [(p, p + 4 * PAGE)];
        ask_ahead(&ranges);
        let (copied, _) = writes(p, p + 4 * PAGE, false).expect("watched");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        ask_rest(&ranges, false);
        let last = journal().notes.range(p / PAGE + 1, p / PAGE + 2).first().map(|n| n.1);
        ask_once_end();
        assert!(last.is_some_and(|last| last > copied), "{last:?} is not after {copied}");
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The runtime maps a view and then tells us; a copy's refresh on another
    /// thread can guard it in between. Told, it is the title's to write: a
    /// block left read-only and forgotten would be an access violation in
    /// title code.
    #[test]
    fn a_block_guarded_before_we_were_told_of_its_view_can_be_written() {
        let _one = crate::watch::one_test_at_a_time();
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write; the
        // view holds it.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK);
            CloseHandle(section);
            view
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        // The refresh, then the runtime's word.
        assert!(guard(at, at + 2 * BLOCK).is_some());
        assert!(!writable(at) && !writable(at + BLOCK));
        title_memory_remapped(at, 2 * BLOCK);
        assert!(writable(at) && writable(at + BLOCK));
        // SAFETY: inside the view; a fault would end the process.
        unsafe { ((at + 8) as *mut u8).write_volatile(1) };
        // Looked at again as new, and guarded again.
        assert_eq!(
            guard(at, at + 2 * BLOCK),
            Some((at / PAGE..at / PAGE + 2).collect())
        );
        assert!(!writable(at));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        let _one = crate::watch::one_test_at_a_time();
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_unmapping(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        let _one = crate::watch::one_test_at_a_time();
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        let _one = crate::watch::one_test_at_a_time();
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
        let _one = crate::watch::one_test_at_a_time();
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A view of guarded pages is mapped anew: it is writable, so the
    /// guarded view checks its pages again (and guards the new view).
    #[test]
    fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
        let _one = crate::watch::one_test_at_a_time();
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        title_memory_remapped(other, SIZE);
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn a_write_told_at_one_view_is_reported_at_the_others() {
        let _one = crate::watch::one_test_at_a_time();
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        writing(other + BLOCK, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        writing(other + BLOCK / 2, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn a_write_is_reported_at_every_checked_view() {
        let _one = crate::watch::one_test_at_a_time();
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]), "the second view's first check");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written yet");
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]), "written through this view, checked second");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    /// A write opens the view it goes through and no other: the others stay
    /// read-only, are told as written, and take writes of their own.
    #[test]
    fn a_write_opens_the_view_it_goes_through() {
        let _one = crate::watch::one_test_at_a_time();
        let (section, one, two) = two_views(BLOCK);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(writable(two) && !writable(one));
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert!(writable(two) && writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        // Written at the view that was left as it was, after the other.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]), "not clean, though never opened");
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // Of a page that was told at one view, a kernel write to the other
        // finds it open.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(!writable(one));
        writing(one, 8);
        assert!(writable(one));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A block the title has just written is not made read-only, and is told
    /// as written at each asking, at every view of it, until it has rested.
    #[test]
    fn a_block_just_written_rests() {
        let _one = crate::watch::one_test_at_a_time();
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        let rests = |rests: bool| REST_IN_TEST.set(std::time::Duration::from_secs(if rests { 3600 } else { 0 }));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        rests(true);
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()), "nothing written: as it was");
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
            assert!(writable(two), "no fault for the next write");
            assert!(writes(two, two + BLOCK, true).is_some() && !published(two, two + BLOCK) && !published(one, one + BLOCK));
            unsafe { ((two + 8) as *mut u8).write(1) };
        }
        rests(false);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What is put in beside a guard is told at every view, once, and the
    /// block stays read-only; until it has had its share.
    #[test]
    fn what_the_title_puts_in_beside_a_guard_is_told() {
        let _one = crate::watch::one_test_at_a_time();
        let (section, one, two) = two_views(BLOCK);
        crate::title_memory_section(section, BLOCK as u64, true);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        assert!(writes(one, one + BLOCK, true).is_some() && writes(two, two + BLOCK, true).is_some());
        put_count(one / BLOCK).store(0, std::sync::atomic::Ordering::Relaxed);
        let put = |byte: u8| {
            // (A change of mapping under way says no for its moment; a block
            // that lost its guard says no for good: a failure, not a hang.)
            let began = std::time::Instant::now();
            loop {
                // SAFETY: a byte of the section's only page.
                let done = put_beside(one / BLOCK, 1, |delta| unsafe { ((one + 100).wrapping_add(delta) as *mut u8).write(byte) });
                if done != Beside::Cannot {
                    return done;
                }
                assert!(began.elapsed().as_secs() < 10, "nothing put in for 10 s: {}", block_state(one));
                std::thread::yield_now();
            }
        };
        for round in 1..4 {
            assert_eq!(put(round), Beside::Done);
            // SAFETY: the view the title reads it by.
            assert_eq!(unsafe { ((two + 100) as *const u8).read_volatile() }, round);
            assert!(!writable(one) && !writable(two) && !published(one, one + BLOCK) && !published(two, two + BLOCK));
            for view in [two, one] {
                assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
                assert_eq!(guard(view, view + BLOCK), Some(Vec::new()));
            }
        }
        for _ in 0..crate::titlewrite::MOST {
            assert_eq!(put(9), Beside::Done);
        }
        assert_eq!(put(9), Beside::Full);
        // A refresh between gives it its share again.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(put(9), Beside::Done);
        // Opened by a fault, it is told by that.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        // SAFETY: a view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(put_beside(one / BLOCK, 1, |_| panic!("it is not guarded")), Beside::Cannot);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // (Gone while the handle is ours: closed, its number is the next
        // section's, whose view beside would be unmapped.)
        crate::title_memory_section_gone(section);
        drop_views(section, &[one, two], BLOCK);
    }

    /// Stores that fault, and copies, as the title makes them: what is there
    /// after, the block's guard and what the next asking says.
    #[test]
    fn stores_and_copies_of_the_title_leave_the_guard() {
        let _one = crate::watch::one_test_at_a_time();
        use std::sync::atomic::{AtomicU32, Ordering};
        unsafe extern "system-unwind" fn real(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
            // SAFETY: by the caller.
            unsafe { std::ptr::copy(from, to, n) };
            to
        }
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        crate::title_memory_section(section, SIZE as u64, true);
        let pages = |view: usize| vec![view / PAGE, view / PAGE + 1];
        assert_eq!(guard(one, one + SIZE), Some(pages(one)));
        assert_eq!(guard(two, two + SIZE), Some(pages(two)));
        let copy = crate::titlewrite::import("memcpy", real as *const () as usize);
        crate::titlewrite::ON_IN_TEST.set(true);
        let copy = if copy == real as *const () as usize {
            crate::titlewrite::copy_for_test(real as *const () as usize)
        } else {
            copy
        };
        // SAFETY: of that signature.
        let copy: unsafe extern "system-unwind" fn(*mut u8, *const u8, usize) -> *mut u8 = unsafe { std::mem::transmute(copy) };
        // No change of mapping meanwhile but the other tests' moments of it:
        // a store that meets one opens the block, as before.
        let mut kept = 0;
        let quiet = || {
            let began = std::time::Instant::now();
            while title_memory_reading_now().is_none() {
                assert!(began.elapsed().as_secs() < 10, "a change of mapping held for 10 s");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        for round in 1..200u32 {
            quiet();
            // SAFETY (all): words of the view.
            unsafe { ((one + 64) as *mut u32).write_volatile(round) };
            let was = unsafe { AtomicU32::from_ptr((two + 64) as *mut u32) }.fetch_sub(1, Ordering::SeqCst);
            assert_eq!((was, unsafe { ((one + 64) as *const u32).read_volatile() }), (round, round - 1));
            let bytes = vec![round as u8; 3000 + round as usize];
            // Over the end of the first block.
            assert_eq!(unsafe { copy((one + BLOCK - 1000) as *mut u8, bytes.as_ptr(), bytes.len()) } as usize, one + BLOCK - 1000);
            let there = unsafe { std::slice::from_raw_parts((two + BLOCK - 1000) as *const u8, bytes.len()) };
            assert!(there == bytes && unsafe { ((two + BLOCK + 2000 + round as usize) as *const u8).read_volatile() } != round as u8);
            kept += usize::from(!writable(one) && !writable(two));
            for view in [one, two] {
                assert_eq!(guard(view, view + SIZE), Some(pages(view)), "round {round}");
                assert_eq!(guard(view, view + SIZE), Some(Vec::new()), "round {round}");
            }
        }
        assert!(kept > 10, "the guard stayed {kept} times: {:?}", crate::titlewrite::DONE);
        // What is there already is not written: nothing to tell.
        for k in 0..10 {
            // SAFETY (all): as above.
            unsafe { ((one + 64) as *mut u32).write_volatile(198) };
            let same = unsafe { std::slice::from_raw_parts((one + BLOCK - 900) as *const u8, 1500) }.to_vec();
            unsafe { copy((one + BLOCK - 900) as *mut u8, same.as_ptr(), same.len()) };
            assert!(!writable(one) && !writable(two), "{k}");
        }
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        // Many stores to a block: it is opened.
        quiet();
        for k in 0..20 {
            unsafe { ((one + 128 + k * 4) as *mut u32).write_volatile(7) };
        }
        assert!(writable(one));
        crate::titlewrite::ON_IN_TEST.set(false);
        crate::title_memory_section_gone(section);
        drop_views(section, &[one, two], SIZE);
    }

    /// Of a page taken before, what is taken again is the kernel's pages
    /// written since; where they are not known, all of it.
    #[test]
    fn what_is_taken_again_is_what_was_written() {
        let _one = crate::watch::one_test_at_a_time();
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let write = |at: usize| {
            // SAFETY: committed pages of ours.
            unsafe { ((p + at) as *mut u8).write_volatile(1) }
        };
        let tracked = track(p, 4 * PAGE, false).expect("watched");
        // (Other tests' memory was here.)
        (0..4).for_each(|page| write(page * PAGE + 5));
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)], "never taken");
        assert!(tracked.take(p, p + 4 * PAGE).is_empty());
        write(PAGE + 5000);
        write(PAGE + 8192);
        write(PAGE + 65535);
        write(2 * PAGE);
        assert_eq!(
            tracked.take(p, p + 4 * PAGE),
            [(p + PAGE + 4096, p + PAGE + 3 * 4096), (p + 2 * PAGE - 4096, p + 2 * PAGE + 4096)]
        );
        write(2 * PAGE + 70);
        // Two askings' writes are in what is taken after both.
        assert!(writes(p, p + 4 * PAGE, false).is_some());
        write(2 * PAGE + 9000);
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p + 2 * PAGE, p + 2 * PAGE + 4096), (p + 2 * PAGE + 8192, p + 2 * PAGE + 12288)]);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The frames pages were last landed in.
    #[test]
    fn landed_pages_are_known_by_their_frame() {
        let _one = crate::watch::one_test_at_a_time();
        static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);
        let landed = &LANDED;
        for page in [0, 5, Landed::PAGES - 1, Landed::PAGES, 7 * Landed::PAGES + 3] {
            assert!(!landed.since(page, 0, 100));
            landed.note(page, 100);
            assert!(landed.since(page, 100, 100) && landed.since(page, 0, 100) && landed.since(page, 90, 110));
            assert!(!landed.since(page, 101, 110));
            landed.note(page, 0x1_0000_0005);
            assert!(landed.since(page, 0x1_0000_0000, 0x1_0000_0007) && !landed.since(page, 0x1_0000_0006, 0x1_0000_0007));
            assert!(!landed.since(page + 1, 0, 0x1_0000_0007));
        }
        landed.note(usize::MAX / 4096, 1);
        assert!(!landed.since(usize::MAX / 4096, 0, 1));
    }

    /// The set of blocks against another of the same.
    #[test]
    fn blocks_are_a_set() {
        let _one = crate::watch::one_test_at_a_time();
        let (set, mut other) = (Blocks::new(), BTreeSet::new());
        let mut seed = 1u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for round in 0..40_000u32 {
            // About the ends of pieces and words.
            let block = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
            if next(3) == 0 {
                assert_eq!(set.remove(block), other.remove(&block));
            } else {
                assert_eq!(set.insert(block), other.insert(block));
            }
            assert_eq!(set.contains(block), other.contains(&block));
            if round.is_multiple_of(64) {
                let a = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
                let b = a + [next(10), next(300), 2 * Blocks::IN_PIECE + next(100)][next(3)];
                assert!(set.range(a..b).eq(other.range(a..b).copied()), "{a}..{b}");
                assert!(set.range(a..).eq(other.range(a..).copied()) && set.range(..).eq(other.iter().copied()));
                assert!(set.range(a..=b).eq(other.range(a..=b).copied()));
                assert_eq!(set.len(), other.len());
            }
        }
        assert_eq!(set.range(5..usize::MAX).next(), other.range(5..).next().copied());
    }

    /// What is known of a block by its bit is so at every view of its page:
    /// the write through one takes the bits of all.
    #[test]
    fn bits_go_at_every_view() {
        let _one = crate::watch::one_test_at_a_time();
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let ask = |at: usize| writes(at, at + SIZE, true).expect("a view");
        for at in [one, two, one, two] {
            ask(at);
        }
        assert!(published(one, one + SIZE) && published(two, two + SIZE));
        let (before, _) = ask(two);
        // SAFETY: the first view, opened by the handler.
        unsafe { ((one + BLOCK + 8) as *mut u8).write(1) };
        assert!(published(one, one + BLOCK) && published(two, two + BLOCK), "the other block is as it was");
        assert!(!published(one + BLOCK, one + SIZE) && !published(two + BLOCK, two + SIZE));
        let told = |at: usize| ask(at).1.iter().find(|w| w.0 == (at + BLOCK) / PAGE).map_or(0, |w| w.1);
        assert!(told(two) > before && told(one) > before);
        drop_views(section, &[one, two], SIZE);
    }

    /// While the kernel writes through one view, the same page at another
    /// is told as written at every asking, and the first is not guarded.
    #[test]
    fn what_the_kernel_writes_through_is_not_guarded_for_another_view() {
        let _one = crate::watch::one_test_at_a_time();
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        let writing = kernel_writing(two, 100);
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]), "the kernel may be writing it");
            assert!(writable(two));
        }
        assert!(!written_since_taken(one, 8), "by whom is not known");
        drop(writing);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // SAFETY: opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What shaders wrote, put in past the guards and told at one view, is
    /// told at the others, whose copies have not got it; and so is what we
    /// wrote while a submission's one asking stands.
    #[test]
    fn what_is_put_in_beside_the_guards_is_told_at_every_view() {
        let _one = crate::watch::one_test_at_a_time();
        let (section, one, two) = two_views(BLOCK);
        writes(two, two + BLOCK, true).expect("a view");
        let (before, _) = writes(two, two + BLOCK, true).expect("a view");
        assert!(published(two, two + BLOCK));
        landed_beside(&[one / 4096 + 3], &[(one + 3 * 4096, 16)]);
        let (_, told) = writes(two, two + BLOCK, true).expect("a view");
        assert!(told.iter().any(|w| w.0 == two / PAGE && w.1 > before), "{told:?} after {before}");
        assert!(landed_lately(two + 3 * 4096, 16, 1) && !landed_lately(two + 4 * 4096, 16, 1));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A view is cut in two by the runtime: until that is done, its pages
    /// count as written wherever else they are shown.
    #[test]
    fn a_view_being_split_leaves_its_pages_unguarded_elsewhere() {
        let _one = crate::watch::one_test_at_a_time();
        const SIZE: usize = 3 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages: Vec<usize> = (0..3).map(|k| one / PAGE + k).collect();
        assert_eq!(guard(one, one + SIZE), Some(pages.clone()));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        let changing = title_memory_remapping();
        title_memory_splitting(two, SIZE);
        title_memory_unmapping(two, SIZE);
        for _ in 0..2 {
            assert_eq!(guard(one, one + SIZE), Some(pages.clone()), "written through the part that stays");
        }
        // The first and last page stay mapped.
        for k in [0, 2] {
            title_memory_remapped(two + k * BLOCK, BLOCK);
            crate::inplace::title_memory_view(two + k * BLOCK, BLOCK, section, (k * BLOCK) as u64);
        }
        drop(changing);
        assert_eq!(guard(one, one + SIZE), Some(pages));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert!(!writable(two) && writable(two + BLOCK) && !writable(two + 2 * BLOCK));
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let _one = crate::watch::one_test_at_a_time();
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let _one = crate::watch::one_test_at_a_time();
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }
}

#[cfg(test)]
mod gpu_only_tests {
    use super::{ANY_GPU_ONLY, BLOCK, GPU_ONLY, GPU_ONLY_RANGES, gpu_only, gpu_only_freed, writes};

    /// A range made GPU-only is that, whole, and nothing around it; `writes`
    /// answers for it without asking anything; freeing it by its start alone
    /// ends it. (Addresses far from any other test's.)
    #[test]
    fn gpu_only_ranges_are_whole_and_end_when_freed() {
        let _one = crate::watch::one_test_at_a_time();
        let at = 0x7e00_0000_0000usize;
        let len = 16 * BLOCK;
        for block in at / BLOCK..(at + len) / BLOCK {
            GPU_ONLY.set(block);
        }
        GPU_ONLY_RANGES.lock().unwrap().push((at, len));
        ANY_GPU_ONLY.store(true, std::sync::atomic::Ordering::Release);
        assert!(gpu_only(at, at + len));
        assert!(gpu_only(at + 100, at + 2 * BLOCK + 5));
        assert!(!gpu_only(at - 1, at + 10), "a byte before it");
        assert!(!gpu_only(at + len - 10, at + len + 1), "a byte after it");
        assert!(!gpu_only(0x7d00_0000_0000, 0x7d00_0000_1000));
        let (_, written) = writes(at, at + 3 * BLOCK, true).expect("watched");
        assert!(written.is_empty());
        gpu_only_freed(at, 0);
        assert!(!gpu_only(at, at + BLOCK));
        assert!(GPU_ONLY_RANGES.lock().unwrap().iter().all(|r| r.0 != at));
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        let _one = crate::watch::one_test_at_a_time();
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }
}

#[cfg(test)]
mod many_askers_tests {
    use super::{PAGE, writes};
    use windows_sys::Win32::System::Memory::*;

    /// Threads that write pages and ask about overlapping ranges at the same
    /// time: whoever wrote a page before asking is told of that write (by
    /// its own asking or by one that took the kernel's answer before it).
    #[test]
    fn no_write_is_lost_between_askers() {
        let _one = crate::watch::one_test_at_a_time();
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 48;
        const THREADS: usize = 8;
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        std::thread::scope(|s| {
            for t in 0..THREADS {
                s.spawn(move || {
                    let mut last = [0u64; PAGES];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..4000 {
                        let page = next(PAGES);
                        let from = page - next(page.min(12) + 1);
                        let to = page + 1 + next((PAGES - page).min(12));
                        // SAFETY: committed memory of ours; what the racing
                        // writers leave in it does not matter.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The same of view memory, which is guarded: what its bits answer
    /// misses no write either, however often blocks are opened and guarded
    /// again between.
    #[test]
    fn no_write_to_views_is_lost_between_askers() {
        let _one = crate::watch::one_test_at_a_time();
        writes_to_views_are_not_lost::<1>(0, 0);
    }

    /// The same with renderer port #6 ([`super::port_guard`]): faults and
    /// refreshes beside one another under the shared lock, each block's state
    /// changed by the holder of its claim.
    #[test]
    fn no_write_to_views_is_lost_between_askers_with_port_6() {
        let _one = crate::watch::one_test_at_a_time();
        writes_to_views_are_not_lost::<1>(0, 1);
    }

    /// Pages at three addresses, a view coming and going, with port #6; and
    /// with half the threads under the shared lock and half under the lock
    /// alone (the switch changes in an A/B run).
    #[test]
    fn no_write_through_another_view_is_lost_with_port_6() {
        let _one = crate::watch::one_test_at_a_time();
        writes_to_views_are_not_lost::<3>(0, 1);
        writes_to_views_are_not_lost::<3>(0, 2);
    }

    /// Resting blocks with port #6, hot ones resting longer.
    #[test]
    fn no_write_to_resting_views_is_lost_with_port_6() {
        let _one = crate::watch::one_test_at_a_time();
        writes_to_views_are_not_lost::<3>(50, 1);
        writes_to_views_are_not_lost::<1>(50, 2);
    }

    /// The same with blocks that rest after a write ([`super::rest`]).
    #[test]
    fn no_write_to_resting_views_is_lost_between_askers() {
        let _one = crate::watch::one_test_at_a_time();
        writes_to_views_are_not_lost::<1>(50, 0);
        writes_to_views_are_not_lost::<3>(50, 0);
    }

    /// The same of pages shown at three addresses, each of which has copies
    /// of its own: a write through any of them, or put past the guards, is
    /// told at all. A fourth view comes and goes meanwhile, and is written
    /// too. (The first assertion fails within a few rounds if a guard holds
    /// for one address only, `VICTORY_VIEW_GUARD=0`.)
    #[test]
    fn no_write_through_another_view_is_lost_between_askers() {
        let _one = crate::watch::one_test_at_a_time();
        writes_to_views_are_not_lost::<3>(0, 0);
    }

    /// `port`: 0, renderer port #6 off; 1, on in all threads; 2, on in every
    /// other thread.
    fn writes_to_views_are_not_lost<const VIEWS: usize>(rest: u64, port: u8) {
        let rest = std::time::Duration::from_micros(rest);
        const PAGES: usize = 12;
        const THREADS: usize = 8;
        // SAFETY: views of a section of our own.
        let (section, all): (usize, [usize; VIEWS]) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (PAGES * PAGE) as u32,
                std::ptr::null(),
            );
            crate::title_memory_section(section as usize, (PAGES * PAGE) as u64, true);
            let all = std::array::from_fn(|_| {
                let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGES * PAGE).Value as usize;
                assert!(at != 0 && at.is_multiple_of(PAGE));
                super::title_memory_remapped(at, PAGES * PAGE);
                crate::title_memory_view(at, PAGES * PAGE, section as usize, 0);
                at
            });
            (section as usize, all)
        };
        let by_bits = std::sync::atomic::AtomicUsize::new(0);
        let port6 = |what: usize| super::PORT6[what].load(std::sync::atomic::Ordering::Relaxed);
        let port6_before = [super::P6_FAULTS, super::P6_GUARDS].map(port6);
        let past = std::sync::atomic::AtomicUsize::new(0);
        let title_beside = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            if VIEWS > 1 {
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::PORT_GUARD_IN_TEST.set(port == 1);
                    let mut last = [0u64; VIEWS];
                    for round in 0..300usize {
                        let (page, asked) = (round * 5 % PAGES, round % VIEWS);
                        // SAFETY (all): a view of one page of the section,
                        // this thread's alone.
                        let one = unsafe {
                            MapViewOfFile(section as _, FILE_MAP_WRITE, 0, (page * PAGE) as u32, PAGE).Value as usize
                        };
                        assert_ne!(one, 0);
                        super::title_memory_remapped(one, PAGE);
                        crate::title_memory_view(one, PAGE, section, (page * PAGE) as u64);
                        unsafe { ((one + THREADS * 8) as *mut u64).write_volatile(round as u64) };
                        let (now, written) =
                            writes(all[asked] + page * PAGE, all[asked] + (page + 1) * PAGE, true).expect("a view");
                        let number = written.first().map_or(0, |w| w.1);
                        assert!(number > last[asked], "page {page}, through a new view: {number} is not after {}", last[asked]);
                        last[asked] = now.max(last[asked]);
                        {
                            let _changing = super::title_memory_remapping();
                            super::title_memory_unmapping(one, PAGE);
                            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: one as *mut _ }) };
                        }
                        last = [last[asked]; VIEWS];
                    }
                });
            }
            for t in 0..THREADS {
                let (by_bits, past, title_beside) = (&by_bits, &past, &title_beside);
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::PORT_GUARD_IN_TEST.set(port == 1 || port == 2 && t % 2 == 1);
                    super::HOT_IN_TEST.set(if rest.is_zero() { 0 } else { 20 });
                    let mut last = [[0u64; PAGES]; VIEWS];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..500 {
                        let page = next(PAGES);
                        let from = page - next(page.min(3) + 1);
                        let to = page + 1 + next((PAGES - page).min(3));
                        // Written through one view, asked about at another.
                        let (through, asked) = (all[next(VIEWS)], next(VIEWS));
                        let (at, last) = (all[asked], &mut last[asked]);
                        let how = if next(4) != 0 {
                            // As in the test above, or after a word of ours,
                            // or past the guard.
                            let word = through + page * PAGE + t * 8;
                            // SAFETY (both): as above.
                            // (Waited for: other tests hold changes of mapping.)
                            // (Some as a copy of the title's, or a store of it, does.)
                            if next(3) == 0
                                && super::put_beside(word / PAGE, 1, |delta| unsafe {
                                    (word.wrapping_add(delta) as *mut u64).write_volatile(3);
                                }) == super::Beside::Done
                            {
                                title_beside.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                                let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                                assert!(number > last[page], "page {page}, beside: {number} is not after {}", last[page]);
                                for l in &mut last[from..to] {
                                    *l = now;
                                }
                                continue;
                            }
                            let reading = (next(3) == 0).then(super::title_memory_reading);
                            let mut h = usize::from(reading.is_some());
                            let beside = reading.as_ref().and_then(|_| crate::inplace::beside(word, 8));
                            if let Some(to) = beside {
                                unsafe { (to as *mut u64).write_volatile(2) };
                                super::landed_beside(&[word / 4096], &[(word, 8)]);
                                past.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                assert_eq!(unsafe { (word as *const u64).read_volatile() }, 2, "put elsewhere");
                            } else {
                                h += 2;
                                if next(4) == 0 {
                                    super::writing(word, 8);
                                    h += 4;
                                }
                                unsafe { (word as *mut u64).write_volatile(1) };
                            }
                            h
                        } else {
                            // Nothing written: what is asked counts as before.
                            by_bits.fetch_add(
                                usize::from(super::published(at + from * PAGE, at + to * PAGE)),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            let (now, _) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                            for l in &mut last[from..to] {
                                *l = now;
                            }
                            continue;
                        };
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(
                            number > last[page],
                            "{VIEWS} views, page {page}, through {:x} ({how}), asked at {:x}: {number} is not after {}",
                            through / PAGE + page,
                            at / PAGE + page,
                            last[page]
                        );
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        if port != 0 {
            let after = [super::P6_FAULTS, super::P6_GUARDS].map(port6);
            assert!(after[0] > port6_before[0] && after[1] > port6_before[1], "port 6: no fault or guard under the shared lock");
        }
        assert!(past.into_inner() > 0, "nothing was put past the guards");
        assert!(title_beside.into_inner() > 0, "nothing of the title's was put in beside the guards");
        // (The view stays: at its address other tests' memory would be told
        // of these writes.)
    }

    /// A range of a placeholder with views in it is known whole, its holes
    /// among it, until something is mapped into one, unmapped from it or
    /// allocated there. A hole that is no placeholder's is asked about.
    #[test]
    fn holes_are_known_until_the_runtime_tells() {
        let _one = crate::watch::one_test_at_a_time();
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 8;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section)
        };
        let map = |block: usize| unsafe {
            let to = at + block * PAGE;
            VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            let view = MapViewOfFile3(
                section,
                GetCurrentProcess(),
                to as *const _,
                (block * PAGE) as u64,
                PAGE,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert_eq!(view.Value as usize, to);
            super::title_memory_remapped(to, PAGE);
        };
        map(1);
        map(5);
        assert!(super::placeholder(at / PAGE) && super::placeholder(at / PAGE + 7) && !super::placeholder(at / PAGE + 5));
        let end = at + BLOCKS * PAGE;
        let ask = |since: u64| -> (u64, Vec<usize>) {
            let (now, written) = writes(at, end, true).expect("a view");
            (now, written.into_iter().filter(|w| w.1 > since).map(|w| w.0 - at / PAGE).collect())
        };
        let (first, all) = ask(0);
        assert_eq!(all, (0..BLOCKS).collect::<Vec<_>>());
        assert!(super::published(at, end), "with its holes");
        // Written; mapped into; unmapped.
        unsafe { ((at + 5 * PAGE) as *mut u8).write_volatile(1) };
        assert!(!super::published(at, end));
        let (second, all) = ask(first);
        assert_eq!(all, [5]);
        map(2);
        assert!(!super::published(at, end));
        let (third, all) = ask(second);
        assert_eq!(all, [2]);
        unsafe { ((at + 2 * PAGE) as *mut u8).write_volatile(1) };
        let (fourth, all) = ask(third);
        assert_eq!(all, [2]);
        super::title_memory_unmapping(at + 5 * PAGE, PAGE);
        unsafe {
            let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: (at + 5 * PAGE) as *mut _ };
            UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
        }
        let (fifth, all) = ask(fourth);
        assert_eq!(all, [5]);
        assert!(super::published(at, end));
        // Told of memory there, though there is none: asked about again.
        super::title_memory_allocated(at, PAGE);
        assert!(!super::published(at, end));
        let (_, all) = ask(fifth);
        assert_eq!(all, []);
        // A reservation of the ordinary kind is no placeholder.
        let plain = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert!(!super::placeholder(plain / PAGE));
        super::look_at_holes();
        assert!(!super::published(at, end), "block 0 stays asked about");
        assert!(super::published(at + PAGE, end), "the others are as they were");
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// Pages mapped into a placeholder, written and unmapped again, each by a
    /// thread of its own as the runtime does it, while others ask about all
    /// of it: what was written, and that a page came or went, is told to
    /// whoever asks after it, and blocks are known by their bits meanwhile.
    #[test]
    fn no_mapping_is_lost_between_askers() {
        let _one = crate::watch::one_test_at_a_time();
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 12;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            for block in 0..BLOCKS - 1 {
                VirtualFree((at + block * PAGE) as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            }
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section as usize)
        };
        let end = at + BLOCKS * PAGE;
        let (stop, by_bits) = (AtomicBool::new(false), AtomicUsize::new(0));
        let number = |written: &[(usize, u64)], block: usize| written.iter().find(|w| w.0 == at / PAGE + block).map_or(0, |w| w.1);
        std::thread::scope(|s| {
            let mappers: Vec<_> = (0..4usize)
                .map(|t| {
                    let number = &number;
                    s.spawn(move || {
                        for round in 0..120 {
                            let block = t * 3 + round % 3;
                            let to = at + block * PAGE;
                            let (before, _) = writes(at, end, true).expect("a view");
                            unsafe {
                                let view = MapViewOfFile3(
                                    section as _,
                                    GetCurrentProcess(),
                                    to as *const _,
                                    (block * PAGE) as u64,
                                    PAGE,
                                    MEM_REPLACE_PLACEHOLDER,
                                    PAGE_READWRITE,
                                    std::ptr::null_mut(),
                                    0,
                                );
                                assert_eq!(view.Value as usize, to);
                                super::title_memory_remapped(to, PAGE);
                                (to as *mut u8).write_volatile(round as u8);
                            }
                            let (mapped, written) = writes(at, end, true).expect("a view");
                            assert!(number(&written, block) > before, "mapped and written: not told");
                            unsafe { ((to + 9) as *mut u8).write_volatile(round as u8) };
                            let (again, written) = writes(to, to + PAGE, true).expect("a view");
                            assert!(number(&written, block) > mapped, "written again: not told");
                            super::title_memory_unmapping(to, PAGE);
                            unsafe {
                                let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: to as *mut _ };
                                assert_ne!(UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER), 0);
                            }
                            let _ = again;
                        }
                    })
                })
                .collect();
            for t in 0..3usize {
                let (stop, by_bits) = (&stop, &by_bits);
                s.spawn(move || {
                    let mut k = t;
                    while !stop.load(Ordering::Relaxed) {
                        k = (k * 5 + 3) % 64;
                        let (from, to) = (at + k % 6 * PAGE, end - k / 8 % 5 * PAGE);
                        by_bits.fetch_add(usize::from(super::published(from, to)), Ordering::Relaxed);
                        assert!(writes(from, to, true).is_some());
                    }
                });
            }
            let failed = mappers.into_iter().map(|m| m.join()).filter(Result::is_err).count();
            stop.store(true, Ordering::Relaxed);
            assert_eq!(failed, 0);
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        // All unmapped: known whole, and nothing but holes.
        writes(at, end, true).expect("a view");
        assert!(super::published(at, end));
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// A block's bit goes with everything that makes it the title's to write,
    /// or forgets it.
    #[test]
    fn bits_go_with_the_guard() {
        let _one = crate::watch::one_test_at_a_time();
        // SAFETY: a view of a section of our own, which stays.
        let at = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (2 * PAGE) as u32, std::ptr::null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize
        };
        let end = at + 2 * PAGE;
        let takes: [&dyn Fn(); 4] = [
            &|| super::title_memory_remapped(at, PAGE),
            // SAFETY: the view.
            &|| unsafe { ((at + 8) as *mut u8).write_volatile(1) },
            &|| super::writing(at, 1),
            // (Told again, as of a view mapped there next: it is read-only.)
            &|| {
                super::title_memory_unmapping(at, PAGE);
                assert!(!super::published(at, end), "forgotten");
                super::title_memory_remapped(at, PAGE);
                let mut old = 0;
                // SAFETY: the view.
                unsafe { VirtualProtect(at as *const _, PAGE, PAGE_READWRITE, &mut old) };
            },
        ];
        for (i, take) in takes.iter().enumerate() {
            writes(at, end, true).expect("a view");
            assert!(super::published(at, end), "{i}");
            take();
            assert!(!super::published(at, end), "{i}");
            assert!(super::published(at + PAGE, end), "{i}: the other block");
        }
        super::title_memory_unmapping(at, 2 * PAGE);
    }

    /// A range's bits are all of its blocks', whatever lies beside them.
    #[test]
    fn bits_of_ranges() {
        let _one = crate::watch::one_test_at_a_time();
        static BITS: super::Bits = super::Bits::new();
        let blocks = [0usize, 1, 63, 64, 65, 127, 128, 200, 65535, 65536, 65537, 1 << 20, (1 << 31) - 1];
        for &b in &blocks {
            assert!(!BITS.all(b, b + 1));
            BITS.set(b);
            assert!(BITS.all(b, b + 1));
        }
        assert!(BITS.all(0, 2) && BITS.all(63, 66) && BITS.all(127, 129) && BITS.all(65535, 65538));
        assert!(!BITS.all(0, 3) && !BITS.all(62, 64) && !BITS.all(65534, 65536) && !BITS.all(5, 5));
        for b in 300..700 {
            BITS.set(b);
        }
        assert!(BITS.all(300, 700) && !BITS.all(299, 700) && !BITS.all(300, 701));
        BITS.clear(511);
        assert!(!BITS.all(300, 700) && BITS.all(300, 511) && BITS.all(512, 700));
        assert!(!BITS.all(1 << 40, (1 << 40) + 1), "outside the address space");
    }
}

/// What a submission asks about together ([`ahead_gap`]).
#[cfg(test)]
mod near_tests {
    use super::*;
    use windows_sys::Win32::System::Memory::*;

    fn rng(seed: &mut u64, n: usize) -> usize {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as usize % n.max(1)
    }

    #[test]
    fn ranges_in_another_are_left_out_and_no_others() {
        assert_eq!(not_in_another(vec![(5, 9), (1, 4), (5, 7), (1, 4), (2, 3), (6, 12), (12, 13)]), [(1, 4), (5, 9), (6, 12), (12, 13)]);
        let mut seed = 5;
        for _ in 0..2000 {
            let all: Vec<(usize, usize)> = (0..rng(&mut seed, 12))
                .map(|_| {
                    let a = rng(&mut seed, 30);
                    (a, a + 1 + rng(&mut seed, 9))
                })
                .collect();
            let kept = not_in_another(all.clone());
            assert!(all.iter().all(|r| kept.iter().any(|k| k.0 <= r.0 && r.1 <= k.1)), "{all:?} {kept:?}");
            assert!(kept.iter().all(|k| all.contains(k)));
            assert!(kept.iter().enumerate().all(|(i, k)| kept.iter().enumerate().all(|(j, o)| i == j || !(o.0 <= k.0 && k.1 <= o.1))));
        }
    }

    /// Copies of ranges of write-watched memory of two reservations, brought
    /// up to date by submissions that each refresh some of them, the title
    /// writing anywhere in between (also between the ranges, and what no
    /// submission has asked about for long): every refresh leaves its copy as
    /// the memory is. `lose`: the control, in which pages' marks are taken
    /// from the kernel without being noted. How many refreshes were wrong.
    fn rounds(near: bool, lose: bool, seed: u64) -> usize {
        const N: usize = 24 << 20;
        NEAR_IN_TEST.set(Some(near));
        // SAFETY: fresh reservations, given back at the end.
        let of = || unsafe { VirtualAlloc(std::ptr::null(), N, MEM_RESERVE | MEM_COMMIT | 0x20_0000, PAGE_READWRITE) } as usize;
        let memory = [of(), of()];
        assert!(memory.iter().all(|&m| m != 0));
        // Copies: their range, the bytes (one per 4 KiB), and per 64 KiB page
        // the asking it was taken after.
        struct Copy {
            at: usize,
            pages: usize,
            held: Vec<u8>,
            taken: Vec<u64>,
        }
        let mut seed = seed;
        let mut copies: Vec<Copy> = (0..40)
            .map(|_| {
                let pages = 1 + rng(&mut seed, 24);
                let first = rng(&mut seed, N / PAGE - pages);
                Copy { at: memory[rng(&mut seed, 2)] + first * PAGE, pages, held: vec![0; pages * 16], taken: vec![0; pages] }
            })
            .collect();
        let mut wrong = 0;
        for round in 1..120u32 {
            for _ in 0..1 + rng(&mut seed, 40) {
                let at = memory[rng(&mut seed, 2)] + rng(&mut seed, N / 4096) * 4096;
                // SAFETY: inside the reservations.
                unsafe { (at as *mut u8).write_volatile(1 + (round % 250) as u8) };
            }
            let some: Vec<usize> = (0..copies.len()).filter(|_| rng(&mut seed, 4) == 0).collect();
            let ranges: Vec<(usize, usize)> = some.iter().map(|&i| (copies[i].at, copies[i].at + copies[i].pages * PAGE)).collect();
            if lose {
                // SAFETY: as above.
                unsafe { ResetWriteWatch(memory[0] as *const _, N) };
            }
            ask_once(&ranges);
            for &i in &some {
                let c = &mut copies[i];
                let (now, notes) = writes(c.at, c.at + c.pages * PAGE, false).expect("write-watched");
                for (page, w) in notes {
                    let k = page - c.at / PAGE;
                    if w > c.taken[k] {
                        for part in 0..16 {
                            // SAFETY: as above.
                            c.held[k * 16 + part] = unsafe { ((c.at + k * PAGE + part * 4096) as *const u8).read_volatile() };
                        }
                        c.taken[k] = now;
                    }
                }
                // SAFETY: as above.
                let is = (0..c.pages * 16).all(|k| c.held[k] == unsafe { ((c.at + k * 4096) as *const u8).read_volatile() });
                wrong += usize::from(!is);
            }
            ask_once_end();
            ask_ahead_done();
        }
        NEAR_IN_TEST.set(None);
        for m in memory {
            // SAFETY: the reservations made above.
            unsafe { VirtualFree(m as *mut _, 0, MEM_RELEASE) };
        }
        wrong
    }

    #[test]
    fn what_lies_between_the_ranges_asked_about_is_found_by_whoever_refreshes_it() {
        let _one = one_test_at_a_time();
        for seed in 1..6 {
            assert_eq!(rounds(true, false, seed), 0, "seed {seed}");
            assert_eq!(rounds(false, false, seed), 0, "seed {seed}, as before");
        }
        assert!(rounds(true, true, 9) > 100, "the control");
    }
}

/// Renderer port #7 ([`port_journal`]): the journal's notes in parts.
#[cfg(test)]
mod port7_tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use windows_sys::Win32::System::Memory::*;

    fn rng(seed: &mut u64, n: usize) -> usize {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as usize % n.max(1)
    }

    /// The parts of a range, its pieces, and what is read of it a part at a
    /// time or holding its parts, over ranges across the parts' bounds.
    #[test]
    fn parts_pieces_and_ranges_agree() {
        let _one = crate::watch::one_test_at_a_time();
        const P: usize = 1 << SHARD_SHIFT;
        assert_eq!(shards_of(0, 0), 0);
        assert_eq!(shards_of(0, 1), 1);
        assert_eq!(shards_of(P - 1, P + 1), 0b11);
        assert_eq!(shards_of(63 * P, 65 * P), 1 << 63 | 1);
        assert_eq!(shards_of(5, 5 + SHARDS * P), u64::MAX);
        assert_eq!(pieces(P - 2, 2 * P + 3), Some(vec![(P - 2, P), (P, 2 * P), (2 * P, 2 * P + 3)]));
        assert_eq!(pieces(0, 1 << 40), None);
        let notes = Notes::new();
        let mut want: BTreeMap<usize, u64> = BTreeMap::new();
        let mut seed = 7;
        for n in 1..4000u64 {
            let page = rng(&mut seed, 70 * P);
            let mut held = notes.hold(shards_of_pages([page]), true);
            held.note(page, WHOLE, n);
            want.insert(page, n);
        }
        for _ in 0..500 {
            let first = rng(&mut seed, 70 * P);
            let last = first + rng(&mut seed, 3 * P);
            let expected: Vec<(usize, u64)> = want.range(first..last).map(|(&p, &w)| (p, w)).collect();
            assert_eq!(notes.range(first, last), expected, "{first}..{last} a part at a time");
            assert_eq!(notes.hold(shards_of(first, last), false).range(first, last), expected, "{first}..{last} held");
        }
        // The whole space: each part once.
        assert_eq!(notes.range(0, usize::MAX / 2), want.iter().map(|(&p, &w)| (p, w)).collect::<Vec<_>>());
        assert_eq!(notes.hold(u64::MAX, false).range(0, usize::MAX / 2).len(), want.len());
    }

    /// Noted out of order (shared noters' numbers may come in any order): a
    /// page's note, and its parts', only go up.
    #[test]
    fn notes_only_go_up() {
        let _one = crate::watch::one_test_at_a_time();
        let mut s = Shard::new();
        assert_eq!(s.note(3, WHOLE, 9), 0);
        assert_eq!(s.note(3, 0b11, 5), 9);
        assert_eq!(s.written[&3], 9);
        assert_eq!(s.parts_since(3, 8), WHOLE, "all of it at 9");
        assert_eq!(s.note(3, 0b100, 12), 9);
        assert_eq!(s.parts_since(3, 9), 0b100);
        // An older whole note leaves the newer part as it is.
        assert_eq!(s.note(3, WHOLE, 10), 12);
        assert_eq!(s.parts_since(3, 10), 0b100);
        assert_eq!(s.parts_since(3, 9), WHOLE);
        assert_eq!(s.written[&3], 12);
    }

    /// Many threads note pages (holding their parts for writing, a number
    /// taken under them) and read ranges with a fresh number (holding their
    /// parts for reading), the parts taken in any mix: every reader sees
    /// every note of a lower number of its range's pages (what keeps a write
    /// from being lost), and nobody waits for ever. (A watchdog fails the
    /// test after 60 s.)
    #[test]
    fn a_fresh_number_sees_every_lower_note_and_nobody_deadlocks() {
        let _one = crate::watch::one_test_at_a_time();
        const P: usize = 1 << SHARD_SHIFT;
        const THREADS: usize = 8;
        const ROUNDS: usize = 3000;
        static NOTES: Notes = Notes::new();
        static NUMBER: AtomicU64 = AtomicU64::new(0);
        let (done, wait) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            // Per thread: what it noted (page, number) and what it read
            // (first, last, number, the notes read).
            type Read = (usize, usize, u64, Vec<(usize, u64)>);
            let logs: Vec<(Vec<(usize, u64)>, Vec<Read>)> = std::thread::scope(|s| {
                let all: Vec<_> = (0..THREADS)
                    .map(|t| {
                        s.spawn(move || {
                            let mut seed = t as u64 * 104_729 + 3;
                            let (mut noted, mut read) = (Vec::new(), Vec::new());
                            for _ in 0..ROUNDS {
                                let first = rng(&mut seed, 200 * P);
                                if rng(&mut seed, 2) == 0 {
                                    // A few pages, some far apart.
                                    let mut pages: Vec<usize> =
                                        (0..1 + rng(&mut seed, 6)).map(|_| first + rng(&mut seed, 3 * P)).collect();
                                    if rng(&mut seed, 4) == 0 {
                                        pages.push(rng(&mut seed, 200 * P));
                                    }
                                    let mut held = NOTES.hold(shards_of_pages(pages.iter().copied()), true);
                                    let now = NUMBER.fetch_add(1, Relaxed) + 1;
                                    for &p in &pages {
                                        held.note(p, WHOLE, now);
                                        noted.push((p, now));
                                    }
                                } else {
                                    let last = first + 1 + rng(&mut seed, 3 * P);
                                    let held = NOTES.hold(shards_of(first, last), false);
                                    let now = NUMBER.fetch_add(1, Relaxed) + 1;
                                    read.push((first, last, now, held.range(first, last)));
                                }
                            }
                            (noted, read)
                        })
                    })
                    .collect();
                all.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut by_page: std::collections::HashMap<usize, Vec<u64>> = Default::default();
            for (noted, _) in &logs {
                for &(p, n) in noted {
                    by_page.entry(p).or_default().push(n);
                }
            }
            by_page.values_mut().for_each(|v| v.sort_unstable());
            let mut checked = 0;
            for (_, read) in &logs {
                for (first, last, now, seen) in read {
                    let seen: std::collections::HashMap<usize, u64> = seen.iter().copied().collect();
                    for (&p, ns) in by_page.iter().filter(|(p, _)| (*first..*last).contains(*p)) {
                        // The highest note below the reader's number.
                        let below = ns.partition_point(|n| n < now);
                        if below > 0 {
                            let wanted = ns[below - 1];
                            let got = seen.get(&p).copied().unwrap_or(0);
                            assert!(got >= wanted, "page {p}: read {got} with number {now}, note {wanted} missed");
                            checked += 1;
                        }
                    }
                }
            }
            assert!(checked > 1000, "only {checked} checks");
            done.send(()).unwrap();
        });
        wait.recv_timeout(std::time::Duration::from_secs(60)).expect("the parts' holders deadlocked (or a check failed)");
    }

    /// The journal's functions themselves, with the switch on in all threads
    /// and in every other one (as in an A/B run): writers and askers of one
    /// region; a submission's one asking standing over another region, its
    /// thread writing there (told with `wrote` or found by its asking), and
    /// other threads asking about that region meanwhile. Whoever wrote a page
    /// before asking is told of that write.
    #[test]
    fn no_write_is_lost_with_port_7() {
        let _one = crate::watch::one_test_at_a_time();
        askers_and_a_submission(1);
        askers_and_a_submission(2);
    }

    /// `port`: 1, renderer port #7 on in all threads; 2, in every other.
    fn askers_and_a_submission(port: u8) {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 48;
        const HALF: usize = PAGES / 2;
        const THREADS: usize = 6;
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        let shared_before = PORT7[P7_SHARED_NOTES].load(Relaxed);
        let skipped_before = PORT7[P7_SKIPPED].load(Relaxed);
        std::thread::scope(|s| {
            // Writers and askers of the first half.
            for t in 0..THREADS {
                s.spawn(move || {
                    PORT_JOURNAL_IN_TEST.set(port == 1 || t % 2 == 0);
                    let mut last = [0u64; HALF];
                    let mut seed = t as u64 * 7919 + 1;
                    for _ in 0..2500 {
                        let page = rng(&mut seed, HALF);
                        let from = page - rng(&mut seed, page.min(8) + 1);
                        let to = page + 1 + rng(&mut seed, (HALF - page).min(8));
                        // SAFETY: committed memory of ours.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                        // Now and then a no-op of the standing asking's.
                        if rng(&mut seed, 16) == 0 {
                            wrote(at + page * PAGE, 8);
                            ask_ahead_done();
                        }
                    }
                });
            }
            // Askers of the second half that write nothing there: they take
            // the kernel's answers from the submission's thread.
            for t in 0..2 {
                s.spawn(move || {
                    PORT_JOURNAL_IN_TEST.set(port == 1 || t == 0);
                    let mut seed = t as u64 * 31 + 5;
                    for _ in 0..3000 {
                        let page = HALF + rng(&mut seed, HALF);
                        let to = (page + 1 + rng(&mut seed, 4)).min(PAGES);
                        let _ = writes(at + page * PAGE, at + to * PAGE, false);
                    }
                });
            }
            // The submission: writes pages of the second half, asks once over
            // all of it, writes more and tells `wrote`, reads everything from
            // the standing asking, ends it.
            s.spawn(move || {
                let mut last = [0u64; HALF];
                let mut seed = 99;
                for round in 0..400 {
                    PORT_JOURNAL_IN_TEST.set(port == 1 || round % 2 == 0);
                    let before: Vec<usize> = (0..3).map(|_| rng(&mut seed, HALF)).collect();
                    for &p in &before {
                        // SAFETY: committed memory of ours.
                        unsafe { ((at + (HALF + p) * PAGE) as *mut u64).write_volatile(round) };
                    }
                    let ranges: Vec<(usize, usize)> =
                        (0..4).map(|k| (at + (HALF + k * 6) * PAGE, at + (HALF + k * 6 + 6) * PAGE)).collect();
                    ask_once(&ranges);
                    let told = rng(&mut seed, HALF);
                    // SAFETY: committed memory of ours.
                    unsafe { ((at + (HALF + told) * PAGE + 64) as *mut u64).write_volatile(round) };
                    wrote(at + (HALF + told) * PAGE + 64, 8);
                    let mut read: Vec<usize> = before.iter().copied().chain([told]).collect();
                    read.sort_unstable();
                    read.dedup();
                    for p in read {
                        let (now, written) =
                            writes(at + (HALF + p) * PAGE, at + (HALF + p + 1) * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + HALF + p).map_or(0, |w| w.1);
                        assert!(number > last[p], "round {round}, page {p}: {number} is not after {}", last[p]);
                        last[p] = now;
                    }
                    ask_ahead_done();
                    ask_once_end();
                }
            });
        });
        assert!(PORT7[P7_SHARED_NOTES].load(Relaxed) > shared_before, "the shared notings ran");
        assert!(PORT7[P7_SKIPPED].load(Relaxed) > skipped_before, "needless takings alone were left out");
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
}

#[cfg(test)]
mod rearm_tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_READWRITE,
        VirtualAlloc, VirtualFree, VirtualQuery,
    };

    /// A committed page is guarded again; one that is not committed any more is
    /// not, and that is counted, as is a fault that gave no address.
    #[test]
    fn a_page_that_cannot_be_guarded_again_is_counted() {
        let _one = crate::watch::one_test_at_a_time();
        // SAFETY: a fresh page of our own.
        let page = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(page, 0);
        let before = NOT_REARMED.load(Relaxed);
        assert!(rearm_guard(Some(page)));
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: a valid out pointer of the right size.
        assert_ne!(unsafe { VirtualQuery(page as *const _, &mut info, size_of_val(&info)) }, 0);
        assert_ne!(info.Protect & PAGE_GUARD, 0, "a committed page is guarded again");
        // SAFETY: our page; decommitted, it is reserved and not committed.
        unsafe { VirtualFree(page as *mut _, 4096, MEM_DECOMMIT) };
        assert!(!rearm_guard(Some(page)), "a page that is not committed cannot be guarded");
        assert!(!rearm_guard(None), "a fault that gave no address");
        assert_eq!(NOT_REARMED.load(Relaxed), before + 2);
        // SAFETY: our allocation.
        unsafe { VirtualFree(page as *mut _, 0, MEM_RELEASE) };
    }
}

/// The kernel's writes into title memory ([`kernel_writing`]) beside guards
/// being set, and the openings done with the guards' lock shared.
#[cfg(test)]
mod kernel_write_tests {
    use super::*;
    use std::os::windows::fs::FileExt;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    use std::sync::mpsc;
    use std::time::Duration;
    use windows_sys::Win32::System::Memory::*;

    /// A section of `pages` pages and `N` views of all of it, told of as the
    /// runtime does; not let go (at its address other tests' memory would be
    /// told of what is written here).
    fn views<const N: usize>(pages: usize) -> (usize, [usize; N]) {
        // SAFETY: a pagefile-backed section of our own.
        let section = unsafe {
            CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (pages * PAGE) as u32, std::ptr::null())
        } as usize;
        assert_ne!(section, 0);
        crate::title_memory_section(section, (pages * PAGE) as u64, true);
        (section, std::array::from_fn(|_| view(section, 0, pages)))
    }

    fn view(section: usize, page: usize, pages: usize) -> usize {
        // SAFETY: a view of a section of ours.
        let at = unsafe { MapViewOfFile(section as _, FILE_MAP_WRITE, 0, (page * PAGE) as u32, pages * PAGE).Value as usize };
        assert_ne!(at, 0);
        title_memory_remapped(at, pages * PAGE);
        crate::title_memory_view(at, pages * PAGE, section, (page * PAGE) as u64);
        at
    }

    fn file_of(bytes: &[u8]) -> std::fs::File {
        use std::io::Write;
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(bytes).unwrap();
        file
    }

    /// A read of the file's start to title memory at `at`: the kernel writes.
    fn read(file: &std::fs::File, at: usize, len: usize) -> std::io::Result<usize> {
        // SAFETY: a view of ours, which this thread alone writes there.
        file.seek_read(unsafe { std::slice::from_raw_parts_mut(at as *mut u8, len) }, 0)
    }

    /// A guard of `asked`, stopped at `step` while the kernel's write of
    /// `written` begins (until it has, or waits for the guard); and when the
    /// guard is done the kernel writes. What the write said.
    fn read_beside_a_guard(step: Step, asked: usize, written: usize) -> std::io::Result<usize> {
        let (began, begin) = mpsc::channel();
        let (opened, open) = mpsc::channel();
        let (done, guarded) = mpsc::channel();
        std::thread::scope(|s| {
            s.spawn(move || {
                PORT_GUARD_IN_TEST.set(true);
                let mut stopped = false;
                IN_FLIGHT_IN_TEST.set(Some(Box::new(move |now| {
                    if now == step && !std::mem::replace(&mut stopped, true) {
                        began.send(()).unwrap();
                        let _ = open.recv_timeout(Duration::from_millis(100));
                    }
                })));
                assert!(writes(asked, asked + PAGE, true).is_some(), "a view");
                IN_FLIGHT_IN_TEST.set(None);
                done.send(()).unwrap();
            });
            PORT_GUARD_IN_TEST.set(true);
            begin.recv_timeout(Duration::from_secs(10)).expect("the guard comes there");
            let file = file_of(&[7; 64]);
            let writing = kernel_writing(written + 64, 64);
            let _ = opened.send(());
            guarded.recv().unwrap();
            let said = read(&file, written + 64, 64);
            drop(writing);
            said
        })
    }

    /// Wherever a guard in flight is when the kernel's write is told of, the
    /// block is open once [`kernel_writing`] has returned and stays so: the
    /// write lands, and the next asking is told of it.
    #[test]
    fn a_guard_in_flight_does_not_meet_the_kernels_write() {
        let _one = crate::watch::one_test_at_a_time();
        let mut met = Vec::new();
        for step in [Step::Found, Step::Noted, Step::ReadOnly] {
            let (_, [at]) = views::<1>(1);
            if let Err(e) = read_beside_a_guard(step, at, at) {
                met.push(format!("{step:?}: {e}"));
                continue;
            }
            let (now, written) = writes(at, at + PAGE, true).unwrap();
            assert!(written.contains(&(at / PAGE, now)), "{step:?}: told as written");
        }
        for step in [Step::AliasFound, Step::AliasNoted, Step::AliasReadOnly] {
            let (_, [asked, other]) = views::<2>(1);
            if let Err(e) = read_beside_a_guard(step, asked, other) {
                met.push(format!("{step:?}: {e}"));
                continue;
            }
            for at in [asked, other] {
                let (now, written) = writes(at, at + PAGE, true).unwrap();
                assert!(written.contains(&(at / PAGE, now)), "{step:?}: told as written");
            }
        }
        assert!(met.is_empty(), "the kernel met a guard: {met:#?}");
    }

    /// A block guarded for another view of its page between a guard's look at
    /// it and its claim: a write of the kernel's noted meanwhile makes that
    /// guard leave the block alone, read-only as it is, and finds it so.
    #[test]
    fn a_block_guarded_for_another_view_meanwhile_is_open_when_the_kernel_writes() {
        let _one = crate::watch::one_test_at_a_time();
        let (_, [at, other]) = views::<2>(1);
        let (noted, has_noted) = mpsc::channel();
        let (found, has_found) = mpsc::channel();
        let (done, guarded) = mpsc::channel();
        std::thread::scope(|s| {
            s.spawn(move || {
                PORT_GUARD_IN_TEST.set(true);
                let mut stopped = false;
                IN_FLIGHT_IN_TEST.set(Some(Box::new(move |now| {
                    if now == Step::Found && !std::mem::replace(&mut stopped, true) {
                        assert!(writes(other, other + PAGE, true).is_some());
                        assert!(!writable(at), "guarded with the other");
                        found.send(()).unwrap();
                        has_noted.recv_timeout(Duration::from_secs(10)).unwrap();
                    }
                })));
                assert!(writes(at, at + PAGE, true).is_some());
                IN_FLIGHT_IN_TEST.set(None);
                done.send(()).unwrap();
            });
            PORT_GUARD_IN_TEST.set(true);
            has_found.recv_timeout(Duration::from_secs(10)).expect("the guard comes there");
            IN_FLIGHT_IN_TEST.set(Some(Box::new(move |now| {
                if now == Step::WriteNoted {
                    noted.send(()).unwrap();
                    guarded.recv_timeout(Duration::from_secs(10)).unwrap();
                }
            })));
            let file = file_of(&[7; 64]);
            let writing = kernel_writing(at + 64, 64);
            IN_FLIGHT_IN_TEST.set(None);
            assert_eq!(read(&file, at + 64, 64).expect("the write lands"), 64);
            drop(writing);
            for at in [at, other] {
                let (now, written) = writes(at, at + PAGE, true).unwrap();
                assert!(written.contains(&(at / PAGE, now)), "told as written");
            }
        });
    }

    /// A block another thread is opening (a fault of the title's, another
    /// read into the same block, a notice), still read-only and noted so no
    /// longer: [`kernel_writing`] returns when it is open.
    #[test]
    fn a_block_being_opened_is_open_when_the_kernel_writes() {
        let _one = crate::watch::one_test_at_a_time();
        let mut met = Vec::new();
        for opener in ["a fault", "another read", "a notice"] {
            let (_, [at]) = views::<1>(1);
            PORT_GUARD_IN_TEST.set(true);
            assert!(writes(at, at + PAGE, true).is_some());
            assert!(!writable(at));
            let (began, begin) = mpsc::channel();
            let (read_done, done) = mpsc::channel();
            std::thread::scope(|s| {
                s.spawn(move || {
                    PORT_GUARD_IN_TEST.set(true);
                    let mut stopped = false;
                    IN_FLIGHT_IN_TEST.set(Some(Box::new(move |now| {
                        if now == Step::Opening && !std::mem::replace(&mut stopped, true) {
                            began.send(()).unwrap();
                            let _ = done.recv_timeout(Duration::from_millis(100));
                        }
                    })));
                    match opener {
                        "a fault" => opened_for_writing(at),
                        "another read" => drop(kernel_writing(at + 4096, 16)),
                        _ => super::writing(at + 4096, 16),
                    }
                    IN_FLIGHT_IN_TEST.set(None);
                });
                begin.recv_timeout(Duration::from_secs(10)).expect("the block is opened");
                let file = file_of(&[7; 64]);
                let writing = kernel_writing(at + 64, 64);
                if let Err(e) = read(&file, at + 64, 64) {
                    met.push(format!("{opener}: {e}"));
                }
                let _ = read_done.send(());
                drop(writing);
            });
        }
        assert!(met.is_empty(), "the kernel met a block being opened: {met:#?}");
    }

    /// Reads of files into view memory beside askings that guard it and
    /// title threads that write it, with renderer port #6: none meets a
    /// read-only page, and each is told to who asks after it.
    #[test]
    fn no_read_meets_a_guard_with_port_6() {
        let _one = crate::watch::one_test_at_a_time();
        let one = reads_beside_askings::<1>();
        let two = reads_beside_askings::<2>();
        println!("reads that met a guard: {one:?} of one view, {two:?} of two");
        assert!(one.0 == 0 && two.0 == 0, "reads that met a guard: {one:?} of one view, {two:?} of two");
    }

    /// How many of how many reads failed.
    fn reads_beside_askings<const VIEWS: usize>() -> (usize, usize) {
        const PAGES: usize = 12;
        const READERS: usize = 4;
        const READS: usize = 3000;
        let (_, all) = views::<VIEWS>(PAGES);
        let (met, reads, left) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(READERS));
        let (met, reads, left) = (&met, &reads, &left);
        struct Done<'a>(&'a AtomicUsize);
        impl Drop for Done<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, SeqCst);
            }
        }
        let rng = |seed: u64| {
            let mut seed = seed * 7919 + 1;
            move |n: usize| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 33) as usize % n
            }
        };
        std::thread::scope(|s| {
            // The refreshes' threads, and the title's that write the memory.
            for t in 0..6usize {
                let mut next = rng(100 + t as u64);
                s.spawn(move || {
                    PORT_GUARD_IN_TEST.set(true);
                    while left.load(SeqCst) != 0 {
                        let at = all[next(VIEWS)];
                        let from = next(PAGES);
                        let to = from + 1 + next(PAGES - from);
                        if t < 4 {
                            assert!(writes(at + from * PAGE, at + to * PAGE, true).is_some());
                        } else {
                            // SAFETY: the view's, this thread's own word; a
                            // guard there is opened by the fault.
                            unsafe { ((at + from * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        }
                    }
                });
            }
            for t in 0..READERS {
                let mut next = rng(t as u64);
                s.spawn(move || {
                    let _done = Done(left);
                    PORT_GUARD_IN_TEST.set(true);
                    let mut last = [[0u64; PAGES]; VIEWS];
                    let file = file_of(&[t as u8 + 1; 64]);
                    for _ in 0..READS {
                        let (through, asked, page) = (next(VIEWS), next(VIEWS), next(PAGES));
                        let into = all[through] + page * PAGE + 4096 * (t + 1);
                        {
                            let _writing = kernel_writing(into, 64);
                            reads.fetch_add(1, SeqCst);
                            if read(&file, into, 64).is_err() {
                                met.fetch_add(1, SeqCst);
                                continue;
                            }
                        }
                        let at = all[asked] + page * PAGE;
                        let (now, written) = writes(at, at + PAGE, true).expect("a view");
                        let number = written.iter().find(|w| w.0 == at / PAGE).map_or(0, |w| w.1);
                        let last = &mut last[asked][page];
                        assert!(number > *last, "{VIEWS} views, page {page}: {number} is not after {last}");
                        *last = now;
                    }
                });
            }
        });
        (met.load(SeqCst), reads.load(SeqCst))
    }

    /// Another view of a guarded page is guarded between [`views_mapped`]'s
    /// look at what is guarded and its claims: what it opens must not be
    /// relied on by that one, or what is written through it is seen by
    /// nobody who asks there.
    #[test]
    fn a_view_mapped_leaves_no_clean_view_beside_an_open_one() {
        let _one = crate::watch::one_test_at_a_time();
        let (section, [guarded, late]) = views::<2>(1);
        PORT_GUARD_IN_TEST.set(true);
        assert!(writes(late, late + PAGE, true).is_some());
        // SAFETY: our view; a guard there is opened by the fault.
        unsafe { (late as *mut u64).write_volatile(1) };
        let read_only = |at: usize| PROTECTED.any(at / BLOCK, at / BLOCK + 1);
        assert!(!read_only(late) && read_only(guarded));
        let mut stopped = false;
        IN_FLIGHT_IN_TEST.set(Some(Box::new(move |now| {
            if now == Step::ViewsFound && !std::mem::replace(&mut stopped, true) {
                std::thread::scope(|s| {
                    s.spawn(|| {
                        PORT_GUARD_IN_TEST.set(true);
                        assert!(writes(late, late + PAGE, true).is_some());
                    });
                });
            }
        })));
        let mapped = view(section, 0, 1);
        IN_FLIGHT_IN_TEST.set(None);
        for (through, name) in [(guarded, "guarded"), (mapped, "mapped"), (late, "late")] {
            // SAFETY: as above.
            unsafe { ((through + 8) as *mut u64).write_volatile(2) };
            let (now, written) = writes(late, late + PAGE, true).unwrap();
            assert!(
                written.contains(&(late / PAGE, now)),
                "a write through `{name}` is not told: {} {} {}",
                block_state(guarded),
                block_state(late),
                block_state(mapped)
            );
        }
    }

    /// Memory comes to be in a hole between a guard's finding nothing there
    /// and its noting so: told of it, we do not go on taking it for a hole
    /// (by its bits: nobody would look at it again).
    #[test]
    fn a_hole_filled_while_it_is_noted_is_no_known_hole() {
        let _one = crate::watch::one_test_at_a_time();
        for how in ["allocated", "soft", "freed"] {
            // SAFETY: a placeholder of our own, two blocks, split; a view in
            // the first.
            let at = unsafe {
                let at = VirtualAlloc2(
                    windows_sys::Win32::System::Threading::GetCurrentProcess(),
                    std::ptr::null(),
                    2 * BLOCK,
                    MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                    PAGE_NOACCESS,
                    std::ptr::null_mut(),
                    0,
                ) as usize;
                assert_ne!(at, 0);
                assert_ne!(VirtualFree(at as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), 0);
                at
            };
            title_memory_remapped(at, 2 * BLOCK);
            let (told, tell) = mpsc::channel();
            let (began, begin) = mpsc::channel();
            std::thread::scope(|s| {
                s.spawn(move || {
                    PORT_GUARD_IN_TEST.set(true);
                    let mut stopped = false;
                    IN_FLIGHT_IN_TEST.set(Some(Box::new(move |now| {
                        if now == Step::Absent && !std::mem::replace(&mut stopped, true) {
                            began.send(()).unwrap();
                            let _ = tell.recv_timeout(Duration::from_millis(100));
                        }
                    })));
                    assert!(writes(at, at + BLOCK, true).is_some());
                    IN_FLIGHT_IN_TEST.set(None);
                });
                PORT_GUARD_IN_TEST.set(true);
                begin.recv_timeout(Duration::from_secs(10)).expect("the guard comes there");
                if how != "freed" {
                    // SAFETY: in place of our placeholder.
                    let got = unsafe {
                        VirtualAlloc2(
                            windows_sys::Win32::System::Threading::GetCurrentProcess(),
                            at as *const _,
                            BLOCK,
                            MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                            PAGE_READWRITE,
                            std::ptr::null_mut(),
                            0,
                        )
                    };
                    assert_eq!(got as usize, at);
                }
                match how {
                    "allocated" => title_memory_allocated(at, BLOCK),
                    "soft" => soft_page_mapped(at, BLOCK),
                    _ => title_memory_freed(at, BLOCK),
                }
                let _ = told.send(());
            });
            let g = guards_shared();
            assert!(!g.held.contains(at / BLOCK) && !published(at, at + BLOCK), "{how}: still taken for a hole");
        }
    }

    /// R2 early-ask records dirty pages into `JOURNAL.notes` without clobbering
    /// `JOURNAL.ahead` / `JOURNAL.kept`, and `with_local_ahead` answers from
    /// the journal with zero extra kernel calls.
    #[test]
    fn r2_early_ask_records_dirty_pages_and_local_ahead_answers_from_journal() {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let _one = crate::watch::one_test_at_a_time();
        let len = 4 * PAGE;
        // SAFETY: allocates a private write-watched region for this test.
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(base, 0);
        // SAFETY: write to page 1 of our own allocation.
        unsafe { ((base + PAGE + 16) as *mut u64).write_volatile(0x1234_5678) };

        let stop = std::sync::atomic::AtomicBool::new(false);
        let early = ask_early_ranges(&[(base, base + len)], &stop);
        assert!(early.holds(base / PAGE, (base + len) / PAGE));
        assert!(early.asked_ranges >= 1);
        assert!(early.written_pages >= 1);
        assert!(!journal().kept, "early ask must not clobber the lane's JOURNAL.kept");

        with_local_ahead(&early.covered, || {
            let (now, notes) = writes(base, base + len, true).expect("answered via LOCAL_AHEAD");
            assert!(now >= early.asked_at);
            assert!(
                notes.iter().any(|&(p, w)| p == base / PAGE + 1 && w >= early.asked_at),
                "page 1 must be present in journal notes"
            );
        });

        // SAFETY: frees our own test allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// What an early asking found is noted before its pages are let go of: an
    /// asking of two pieces that stands at its second (somebody holds it) has
    /// the first one's answer in the journal. Noted at the end of all pieces,
    /// another asking about the first piece was told that nothing was written
    /// there, the kernel having said so once, and a submission prepared in
    /// between read what its copy held before.
    #[test]
    fn r2_an_early_asking_notes_a_piece_before_it_lets_go_of_it() {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let _one = crate::watch::one_test_at_a_time();
        // (Further apart than what is asked about together.)
        let apart = 2 * WIDE_GAP;
        let len = (apart + 1) * PAGE;
        // SAFETY: private write-watched allocation for this test.
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(base, 0);
        let first = base / PAGE;
        // SAFETY: the test's own memory.
        unsafe { ((base + 32) as *mut u64).write_volatile(1) };
        let second = Asking::hold(first + apart, first + apart + 1);
        let asking = std::thread::spawn(move || {
            let stop = std::sync::atomic::AtomicBool::new(false);
            ask_early_ranges(&[(base, base + PAGE), (base + apart * PAGE, base + (apart + 1) * PAGE)], &stop)
        });
        let began = std::time::Instant::now();
        let noted = || !journal().notes.range(first, first + 1).is_empty();
        while !noted() && began.elapsed().as_secs() < 5 {
            std::thread::yield_now();
        }
        let there = noted();
        drop(second);
        let early = asking.join().unwrap();
        assert!(there, "the first piece is not noted, and nobody is kept from asking about it");
        assert!(early.holds(first, first + 1) && early.holds(first + apart, first + apart + 1));
        // SAFETY: frees our test allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// R2 check mode (`install_early_and_ask(..., check = true)`) detects and
    /// counts pages written between submit-time early ask and the lane turn,
    /// and notes them into the journal so check mode is lossless.
    #[test]
    fn r2_install_early_check_mode_catches_writes_between_submit_and_turn() {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let _one = crate::watch::one_test_at_a_time();
        let len = 4 * PAGE;
        // SAFETY: private write-watched allocation for this test.
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(base, 0);
        // SAFETY: initial write to page 0 before submit-time ask.
        unsafe { ((base + 32) as *mut u64).write_volatile(1) };

        let stop = std::sync::atomic::AtomicBool::new(false);
        let early = ask_early_ranges(&[(base, base + len)], &stop);
        assert!(early.holds(base / PAGE, (base + len) / PAGE));

        // Clean case: no writes between early ask and turn -> 0 diffs.
        let clean_stats = install_early_and_ask(&early.covered, &[], true);
        assert_eq!(clean_stats.check_diffs, 0);
        assert_eq!(clean_stats.check_pages, 0);
        ask_once_end();

        // Rogue write to page 2 between submit-time ask and turn -> caught!
        let early2 = ask_early_ranges(&[(base, base + len)], &stop);
        // SAFETY: write to page 2 after submit-time ask.
        unsafe { ((base + 2 * PAGE + 64) as *mut u64).write_volatile(2) };
        let diff_stats = install_early_and_ask(&early2.covered, &[], true);
        assert_eq!(diff_stats.check_diffs, 1);
        assert!(diff_stats.check_pages >= 1);
        // Verify page 2 was noted in journal (lossless check mode).
        let (_, notes) = writes(base, base + len, true).unwrap();
        assert!(notes.iter().any(|&(p, _)| p == base / PAGE + 2));
        ask_once_end();

        // SAFETY: frees our test allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// R2 our-write invalidation rules:
    /// - `OurWriteGuard` invalidates while active and marks direct+any buckets on drop.
    /// - `note_beside_write` invalidates `ANY_WRITE_BUCKET` (fills/textures) without
    ///   forcing a kernel re-ask on `DIRECT_WRITE_BUCKET` (journal already updated).
    /// - `note_global_our_write` invalidates everything from earlier generations.
    #[test]
    fn r2_our_write_guard_and_beside_invalidation_rules() {
        let _one = crate::watch::one_test_at_a_time();
        let addr_a = 0x1000_0000usize;
        let addr_b = 0x2000_0000usize;
        let addr_c = 0x3000_0000usize;

        let gen0 = our_write_gen();
        assert!(our_direct_writes_clean(addr_a / PAGE, addr_a / PAGE + 1, gen0));
        assert!(our_any_writes_clean(addr_a, addr_a + PAGE, gen0));

        {
            let _guard = our_write_guard(addr_a, PAGE);
            // Active direct write conservatively reports not-clean everywhere.
            assert!(!our_direct_writes_clean(addr_a / PAGE, addr_a / PAGE + 1, gen0));
            assert!(!our_direct_writes_clean(addr_b / PAGE, addr_b / PAGE + 1, gen0));
            assert!(!our_any_writes_clean(addr_b, addr_b + PAGE, gen0));
        }

        // After drop: addr_a is dirty, distant addr_b is clean again.
        assert!(!our_direct_writes_clean(addr_a / PAGE, addr_a / PAGE + 1, gen0));
        assert!(!our_any_writes_clean(addr_a, addr_a + PAGE, gen0));
        assert!(our_direct_writes_clean(addr_b / PAGE, addr_b / PAGE + 1, gen0));
        assert!(our_any_writes_clean(addr_b, addr_b + PAGE, gen0));

        // Beside landing only bumps ANY_WRITE_BUCKET, not DIRECT_WRITE_BUCKET.
        let gen1 = our_write_gen();
        note_beside_write(&[(addr_c, PAGE)], &[]);
        assert!(our_direct_writes_clean(addr_c / PAGE, addr_c / PAGE + 1, gen1));
        assert!(!our_any_writes_clean(addr_c, addr_c + PAGE, gen1));
        assert!(our_any_writes_clean(addr_b, addr_b + PAGE, gen1));

        // Global write (`Step::Run`) invalidates all earlier generations.
        let gen2 = our_write_gen();
        assert!(our_direct_writes_clean(addr_b / PAGE, addr_b / PAGE + 1, gen2));
        note_global_our_write();
        assert!(!our_direct_writes_clean(addr_b / PAGE, addr_b / PAGE + 1, gen2));
        assert!(!our_any_writes_clean(addr_b, addr_b + PAGE, gen2));
    }

    #[test]
    fn hot_rest_spreads_expiry_across_blocks_and_survives_frame_hitches() {
        let _one = crate::watch::one_test_at_a_time();
        super::REST_IN_TEST.set(std::time::Duration::from_millis(3));
        super::HOT_IN_TEST.set(1000);
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                super::REST_IN_TEST.set(std::time::Duration::ZERO);
                super::HOT_IN_TEST.set(0);
            }
        }
        let _reset = Reset;

        // Per-block phase jitter spreads a saturated hot block's expiry across [750ms, 1250ms)
        // so blocks opened on the same frame do not expire simultaneously in one frame.
        let rest = std::time::Duration::from_millis(3);
        let opened = super::Opened { at: std::time::Instant::now(), hot: 10, late: 0 };
        let mut min_ms = u128::MAX;
        let mut max_ms = 0u128;
        let mut distinct = std::collections::HashSet::new();
        for block in 0x1000..0x1100usize {
            let d = opened.rest(block, rest).as_millis();
            assert!((750..1250).contains(&d), "jittered hot rest out of [750, 1250) ms: {d} ms");
            min_ms = min_ms.min(d);
            max_ms = max_ms.max(d);
            distinct.insert(d);
        }
        assert!(distinct.len() > 32, "expected wide expiry spread, got {} distinct ms values", distinct.len());
        assert!(max_ms - min_ms >= 350, "expected >= 350 ms spread, got {}..{}", min_ms, max_ms);

        // A hot block written again 110 ms after its rest ended (a hitch; previously > 53 ms reset
        // it to hot=0) keeps its heat instead of falling into a per-frame VirtualProtect death spiral.
        let g = super::guards();
        let block = 0x7_7777usize;
        let hot5 = super::Opened { at: std::time::Instant::now(), hot: 5, late: 0 }.rest(block, rest);
        {
            let mut map = g.opened.lock().unwrap();
            map.insert(
                block,
                super::Opened { at: std::time::Instant::now() - hot5 - std::time::Duration::from_millis(110), hot: 5, late: 0 },
            );
        }
        g.opened(block);
        let after_hitch = g.opened.lock().unwrap().get(&block).copied().unwrap();
        assert_eq!(after_hitch.hot, 5, "expected the heat kept after a 110ms hitch");
        assert_eq!(after_hitch.late, 1);

        // Late for the third time in a row, it is no hitch: the block is written every few frames,
        // and goes cold.
        {
            let mut map = g.opened.lock().unwrap();
            map.insert(
                block,
                super::Opened { at: std::time::Instant::now() - hot5 - std::time::Duration::from_millis(110), hot: 5, late: 2 },
            );
        }
        g.opened(block);
        let third = g.opened.lock().unwrap().get(&block).copied().unwrap();
        assert_eq!((third.hot, third.late), (0, 0), "expected a block late three times in a row to go cold");

        // A cold block written again 110 ms later (every third frame or so) stays cold: resting it
        // would refresh every copy over it at every asking for one write in three frames.
        {
            let mut map = g.opened.lock().unwrap();
            map.insert(block, super::Opened { at: std::time::Instant::now() - std::time::Duration::from_millis(110), hot: 0, late: 0 });
        }
        g.opened(block);
        let cold = g.opened.lock().unwrap().get(&block).copied().unwrap();
        assert_eq!(cold.hot, 0, "expected a cold block to stay cold after 110ms");

        // A cold block written again 20 ms later (the next frame) grows hot.
        {
            let mut map = g.opened.lock().unwrap();
            map.insert(block, super::Opened { at: std::time::Instant::now() - std::time::Duration::from_millis(20), hot: 0, late: 0 });
        }
        g.opened(block);
        let entered = g.opened.lock().unwrap().get(&block).copied().unwrap();
        assert_eq!(entered.hot, 2, "expected hot promotion on a next-frame write");

        // After a longer pause (> HOT_GRACE past rest, < HOT_COOLDOWN), step down gently instead of snapping to 0.
        {
            let mut map = g.opened.lock().unwrap();
            map.insert(
                block,
                super::Opened {
                    at: std::time::Instant::now() - std::time::Duration::from_millis(1700),
                    hot: 8,
                    late: 0,
                },
            );
        }
        g.opened(block);
        let after_pause = g.opened.lock().unwrap().get(&block).copied().unwrap();
        assert_eq!(after_pause.hot, 7, "expected gentle cooldown from 8 -> 7");
        g.opened.lock().unwrap().remove(&block);
    }

    #[test]
    fn query_uncommitted_matches_virtual_query_across_windows_allocation_kinds() {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_ALL_ACCESS, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile, PAGE_NOACCESS, PAGE_READWRITE, UnmapViewOfFile,
            VirtualAlloc, VirtualAlloc2, VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        const LEN: usize = 8 * BLOCK;

        // 1. Placeholder reservation: wholly uncommitted, is_placeholder == true.
        // SAFETY: reserves an unused placeholder range and frees it before returning.
        let ph = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                LEN,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            )
        } as usize;
        assert_ne!(ph, 0);
        let ph_block = ph / BLOCK;
        let (end, is_ph) = super::query_uncommitted(ph_block);
        assert!(is_ph, "expected placeholder flag on MEM_RESERVE_PLACEHOLDER");
        assert_eq!(end, super::uncommitted_end_vq(ph_block));
        assert_eq!(end, ph_block + 8);
        // SAFETY: matches VirtualAlloc2 above.
        unsafe { VirtualFree(ph as *mut _, 0, MEM_RELEASE) };

        // 2. Private MEM_RESERVE (0 committed): wholly uncommitted, is_placeholder == false.
        // SAFETY: reserves private address space and frees it below.
        let res = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(res, 0);
        let res_block = res / BLOCK;
        let (end, is_ph) = super::query_uncommitted(res_block);
        assert!(!is_ph);
        assert_eq!(end, super::uncommitted_end_vq(res_block));
        assert_eq!(end, res_block + 8);

        // 3. Partially committed private VAD (first 2 blocks committed, rest reserved).
        // SAFETY: commits 2 blocks inside `res`.
        let c = unsafe { VirtualAlloc(res as *mut _, 2 * BLOCK, MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_eq!(c, res);
        assert_eq!(super::query_uncommitted(res_block), (res_block, false));
        assert_eq!(super::query_uncommitted(res_block + 2), (super::uncommitted_end_vq(res_block + 2), false));
        assert_eq!(super::query_uncommitted(res_block + 2).0, res_block + 8);

        // 4. Fully committed private VAD.
        // SAFETY: commits the remaining 6 blocks inside `res`.
        let c2 = unsafe { VirtualAlloc((res + 2 * BLOCK) as *mut _, 6 * BLOCK, MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_eq!(c2, res + 2 * BLOCK);
        assert_eq!(super::query_uncommitted(res_block), (res_block, false));
        // SAFETY: frees `res`.
        unsafe { VirtualFree(res as *mut _, 0, MEM_RELEASE) };

        // 5. Mapped section view (`MapViewOfFile`): MUST report committed (`end == block`), never uncommitted!
        // SAFETY: creates a temporary pagefile-backed section, maps it, then unmaps and closes it.
        unsafe {
            let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, LEN as u32, std::ptr::null());
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, LEN);
            assert!(!view.Value.is_null());
            let v_block = view.Value as usize / BLOCK;
            assert_eq!(super::query_uncommitted(v_block), (v_block, false));
            UnmapViewOfFile(view);
            CloseHandle(section);
        }
    }
}
