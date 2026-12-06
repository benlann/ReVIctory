use super::*;

/// A round asks for one pass, however many slots it wrote; none where it
/// wrote none; and what it wrote with the switch off is not asked for
/// when it is on again.
#[test]
fn a_round_that_wrote_textures_asks_for_one_pass() {
    let fresh = std::sync::atomic::AtomicU64::new(0);
    assert_eq!(super::take_fresh(&fresh, true), None);
    fresh.fetch_add(17, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(super::take_fresh(&fresh, true), Some(17));
    assert_eq!(super::take_fresh(&fresh, true), None);
    fresh.fetch_add(3, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(super::take_fresh(&fresh, false), None);
    assert_eq!(super::take_fresh(&fresh, true), None);
}

/// On a full card a slot stops showing a texture of the same description
/// elsewhere (most often another one streamed in), and of another size;
/// another level of the same placed texture is the right texture and
/// stays.
#[test]
fn on_a_full_card_a_slot_shows_no_other_texture() {
    const TEXTURE_2D: u32 = 3;
    let resource = |width: u32, height: u32, levels: u32| {
        let mut r = [0u32; 14];
        r[0] = TEXTURE_2D;
        (r[4], r[6], r[7], r[8]) = (width, height, 1 | levels << 16, 71);
        r
    };
    let view = |r: [u32; 14], address: u64, first: u32| {
        let mut d = [0u32; 16];
        (d[0], d[1], d[4]) = (71, 4, first);
        (d[10], d[11]) = (address as u32, (address >> 32) as u32);
        View::Placed(false, r, d)
    };
    let road = view(resource(1024, 1024, 11), 0x1_0000_0000, 0);
    // The same texture, viewed from its third level: kept.
    let sharper = view(resource(1024, 1024, 11), 0x1_0000_0000, 2);
    assert_eq!(kin(&road, &sharper), Kin::Same);
    assert!(!shows_another(&road, &sharper));
    // One of the same description at another address: another texture.
    let other = view(resource(1024, 1024, 11), 0x2_0000_0000, 0);
    assert_eq!(kin(&road, &other), Kin::Moved);
    assert!(shows_another(&road, &other));
    // Of another size.
    let smaller = view(resource(512, 512, 10), 0x2_0000_0000, 0);
    assert_eq!(kin(&road, &smaller), Kin::Sized);
    assert!(shows_another(&road, &smaller));
    // The very view: nothing to change.
    assert!(!shows_another(&road, &road.clone()));
    // Not kept on a full card unless asked for (`VICTORY_KEEP_SHOWN_FULL=1`).
    assert!(!keep_shown_full());
}

/// A slot unmade every other frame is counted each time, and as two
/// frames apart from the second time on; others alone.
#[cfg(feature = "diagnostics")]
#[test]
fn a_slot_unmade_every_other_frame_is_counted_two_frames_apart() {
    let view = View::Shader(0x1234_5670, None);
    let heap = 0x5eed_0000_usize;
    for _ in 0..3 {
        flap_note(heap, 7, &view, Unshown::ShowAfter);
        flap_note(heap, 8, &view, Unshown::Away);
        crate::frame::test_advance();
        crate::frame::test_advance();
    }
    flap_note(heap, 7, &view, Unshown::Waits);
    let flaps = FLAPS.lock().unwrap();
    let Some(flaps) = flaps.as_ref() else {
        // (Drained by a line: another test moved the frames past it.)
        return;
    };
    if let (Some(a), Some(b)) = (flaps.get(&(heap, 7)), flaps.get(&(heap, 8))) {
        assert_eq!((a.times, a.why[Unshown::ShowAfter as usize], a.why[Unshown::Waits as usize]), (4, 3, 1));
        assert!(a.two_apart >= 2);
        assert_eq!((b.times, b.why[Unshown::Away as usize]), (3, 3));
    }
}

/// A cache's twin slot counts as the thread's own (movable) only while
/// it is being made, and on that thread only.
#[test]
fn a_cached_twin_is_movable_while_made_on_its_thread() {
    let twin = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x5eed_0040 };
    let other = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x5eed_0080 };
    assert!(!own_twin(twin));
    with_own_twin(twin, || {
        assert!(own_twin(twin));
        assert!(!own_twin(other));
        assert!(!std::thread::spawn(move || own_twin(twin)).join().unwrap());
    });
    assert!(!own_twin(twin));
}

/// The flap watch counts texture views only: not the title's null view
/// (resource 0) nor a placed buffer view (capture-1's lamp slots).
#[cfg(feature = "diagnostics")]
#[test]
fn the_flap_watch_leaves_out_null_and_buffer_views() {
    assert!(!flap_texture(&View::Shader(0, None)));
    let buffer = View::Placed(false, [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0; 16]);
    assert!(!flap_texture(&buffer));
    let texture = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
    assert!(flap_texture(&texture));
}

/// Every host sampler heap backs all 2,048 hardware descriptors and
/// reserves slot 2,047 as a null sentinel so `umin(index, 2047)` in
/// `victory-shader` never reads past smaller title sampler heaps.
#[test]
fn sampler_heaps_back_2048_slots_and_reserve_null_sentinel() {
    let Some(small) = HostHeap::new(true, 16) else { return };
    // SAFETY: live heap query.
    assert_eq!(unsafe { small.heap.GetDesc().NumDescriptors }, 2048);
    assert_eq!(small.count, 16);
    let Some(full) = HostHeap::new(true, 2048) else { return };
    // SAFETY: live heap query.
    assert_eq!(unsafe { full.heap.GetDesc().NumDescriptors }, 2048);
    assert_eq!(full.count, 2047);
}

/// A view of a host copy that begins at a later level shows the same
/// levels of it.
#[test]
fn views_count_from_the_first_level_of_the_host_copy() {
    let view = |first, levels, clamp| {
        let mut desc = srv_desc(&[98, 4, 5768, 0, first, levels, 0, 0, 0, 0]);
        desc.Anonymous.Texture2D.ResourceMinLODClamp = clamp;
        from_base(&mut desc, 3, 10);
        // SAFETY: the member its dimension says.
        let t = unsafe { desc.Anonymous.Texture2D };
        (t.MostDetailedMip, t.MipLevels, t.ResourceMinLODClamp)
    };
    assert_eq!(view(3, 4, 0.0), (0, 4, 0.0));
    assert_eq!(view(5, u32::MAX, 5.5), (2, u32::MAX, 2.5));
    // (Two levels the copy has not.)
    assert_eq!(view(1, 4, 0.0), (0, 2, 0.0));
}

/// 2D textures and arrays, 1D and 3D textures and cubes have a neutral
/// stand-in of their dimension; integer and multisampled views a null
/// view.
#[test]
fn a_texture_not_there_yet_has_a_neutral_stand_in() {
    let Some(host) = host() else { return };
    // SAFETY: plain heap creation and queries.
    unsafe {
        let heap: ID3D12DescriptorHeap = host
            .device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                ..Default::default()
            })
            .unwrap();
        let at = heap.GetCPUDescriptorHandleForHeapStart();
        let view = |format, dimension| View::Shader(0, Some([format, dimension, 5768, 0, 0, 1, 0, 1, 0, 0]));
        let stand = |format, dimension| neutral_for(&view(format, dimension), at).map(|t| t.GetDesc());
        for dimension in [2, 3, 4, 5, 8, 9, 10] {
            let desc = stand(98, dimension).unwrap_or_else(|| panic!("dimension {dimension}"));
            let (want, slices) = match dimension {
                2 | 3 => (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 1),
                // A 2D-array stand-in covers up to 256 slices (`NEUTRAL_SLICES`),
                // so slices >= 1 do not sample out of bounds while streaming.
                5 => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 256),
                8 => (D3D12_RESOURCE_DIMENSION_TEXTURE3D, 1),
                9 | 10 => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 6),
                _ => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1),
            };
            assert_eq!((desc.Dimension, desc.DepthOrArraySize), (want, slices), "dimension {dimension}");
        }
        // R8G8B8A8_UINT, R32_UINT; multisampled.
        assert!(stand(30, 4).is_none());
        assert!(stand(42, 5).is_none());
        assert!(stand(98, 6).is_none());
        // The occlusion image's R32_FLOAT, and as the depth formats are
        // read: no gray.
        assert!(stand(41, 4).is_none());
        assert!(stand(46, 4).is_none());
        assert!(host.device.GetDeviceRemovedReason().is_ok());
    }
}

/// A slot written with a view of a texture the card has whole, as title
/// memory has it, shows it at the write; not while its upload is on its
/// way, nor once its memory changed, nor for levels the copy is without:
/// then it waits for the pass, gray.
#[test]
fn a_slot_shows_at_once_what_the_card_has() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    let _one = crate::watch::one_test_at_a_time();
    if host().is_none() || !show_known() || !wait_standin() || !crate::resource::held_only() {
        return;
    }
    // 256x256 BC7, nine levels, whole pages of it the table's.
    let resource = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
    let len = (crate::resource::placed_bytes(&resource).unwrap() as usize).next_multiple_of(64 << 10);
    // SAFETY: memory of our own that stays.
    let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    crate::soft::title_memory_soft(at, len, true);
    let texture = crate::resource::texture_at(at as u64, &resource).unwrap();
    crate::resource::want_level(texture, 2);
    let copy = crate::resource::host_copy(texture).unwrap();
    assert_eq!(copy.base, 2);
    // (Other tests' submissions begun before the texture was made hold
    // its slots back: until they have run.)
    let began = std::time::Instant::now();
    while crate::pool::begun_before(&copy.texture).is_some() && began.elapsed().as_secs() < 20 {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let heap = HostHeap::new(false, 16).unwrap();
    let mut slots = [[0u32; 8]; 16];
    let mut written = 0u32;
    // What slot after slot shows once written with a view from `first`:
    // the texture, or the stand-in.
    let mut shows = |first: u32| {
        let index = written;
        written += 1;
        let handle = slots[index as usize].as_mut_ptr() as u64;
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[2], desc[4], desc[5]) = (98, 4, 5768, first, 9 - first);
        (desc[10], desc[11]) = (at as u32, (at as u64 >> 32) as u32);
        crate::descriptor::record(handle, View::Placed(false, resource, desc));
        heap.mirror(index, handle, false);
        let kept = heap.kept_in(index);
        assert!(kept.is_some(), "never nothing");
        heap.made.get(index) == Some(record_key(handle)) && kept.is_some_and(|k| k.as_raw() == copy.texture.as_raw())
    };
    use windows::core::Interface;
    // Made, not filled; filled by a submission that has not run; filled.
    assert!(!shows(2));
    *copy.holds.lock().unwrap() = Some((2, crate::texture::Digest(7)));
    copy.filled_by(crate::watch::next_asking(), u64::MAX);
    assert!(!shows(2));
    copy.filled_by(crate::watch::next_asking(), 0);
    assert!(shows(2));
    // Smaller levels alone, and larger ones than the copy has.
    assert!(shows(4));
    assert!(!shows(0));
    // Its memory written, and read again.
    crate::soft::title_memory_soft(at, len, true);
    assert!(!shows(2));
    copy.read_again(crate::watch::next_asking());
    assert!(shows(2));
    // Bytes coming into it, told once they are there: what was read of it
    // is not known to be what is there, however often it is read.
    let one = crate::soft::title_memory_coming(&[(at + 100, 8)]);
    let two = crate::soft::title_memory_coming(&[(at, len), (at + 200, 1)]);
    assert!(!shows(2));
    copy.read_again(crate::watch::next_asking());
    drop(one);
    assert!(!shows(2));
    drop(two);
    assert!(shows(2));
    crate::soft::title_memory_soft(at, len, false);
    assert!(!shows(2), "not the table's: nothing tells of its changes");
}

/// A slot that shows a texture and is written with a view of the same
/// texture elsewhere goes on showing its copy only if that holds what the
/// new place does: not if both places hold another texture by now, which
/// the copy was not filled from.
#[test]
fn a_moved_texture_is_kept_for_what_its_copy_holds() {
    use windows::core::Interface;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    let _one = crate::watch::one_test_at_a_time();
    if host().is_none() || !show_known() || !wait_standin() || !crate::resource::held_only() || !keep_moved() {
        return;
    }
    let resource = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
    let bytes = crate::resource::placed_bytes(&resource).unwrap() as usize;
    let len = bytes.next_multiple_of(64 << 10);
    // SAFETY: memory of our own that stays: place a and place b.
    let a = unsafe { VirtualAlloc(std::ptr::null(), 2 * len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    let b = a + len;
    let fill = |at: usize, seed: usize| {
        // SAFETY: `len` bytes of it.
        let to = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, len) };
        to.iter_mut().enumerate().for_each(|(i, byte)| *byte = ((i * 7 + seed * 31) % 251) as u8 + 1);
    };
    crate::soft::title_memory_soft(a, 2 * len, true);
    fill(a, 1);
    let texture = crate::resource::texture_at(a as u64, &resource).unwrap();
    crate::resource::want_level(texture, 0);
    let copy = crate::resource::host_copy(texture).unwrap();
    let began = std::time::Instant::now();
    while crate::pool::begun_before(&copy.texture).is_some() && began.elapsed().as_secs() < 20 {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    // SAFETY: as above.
    let held = crate::texture::digest(unsafe { std::slice::from_raw_parts(a as *const u8, bytes) });
    *copy.holds.lock().unwrap() = Some((0, held));
    copy.filled_by(crate::watch::next_asking(), 0);
    let heap = HostHeap::new(false, 16).unwrap();
    let mut slots = [[0u32; 8]; 8];
    let mut write = |index: u32, at: usize, first: u32| {
        let handle = slots[index as usize].as_mut_ptr() as u64;
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[2], desc[4], desc[5]) = (98, 4, 5768, first, 9 - first);
        (desc[10], desc[11]) = (at as u32, (at as u64 >> 32) as u32);
        crate::descriptor::record(handle, View::Placed(false, resource, desc));
        heap.mirror(index, handle, false);
    };
    let shows = |index: u32| heap.kept_in(index).is_some_and(|k| k.as_raw() == copy.texture.as_raw());
    for index in 0..5 {
        write(index, a, 0);
        assert!(shows(index));
    }
    // Moved: the new place holds it, the old one too, or not any more.
    fill(b, 1);
    write(0, b, 0);
    assert!(shows(0), "the same texture, at both places");
    fill(a, 3);
    write(1, b, 0);
    assert!(shows(1), "the same texture, at the new place");
    // Another texture there, and at both places: what the slot shows is
    // neither's.
    // Moved to a place with the smaller levels alone, with another texture
    // where its larger ones would be: the same, as far as the view goes.
    let small = crate::resource::placed_bytes_from(&resource, 2).unwrap() as usize;
    assert!(small < bytes);
    fill(b, 1);
    let parts = {
        // SAFETY: as above.
        let there = unsafe { std::slice::from_raw_parts(b as *const u8, bytes) };
        vec![(small, crate::texture::digest(&there[..small]))]
    };
    // SAFETY: as above.
    unsafe { std::ptr::write_bytes((b + small) as *mut u8, 9, bytes - small) };
    write(5, a, 0);
    assert!(shows(5));
    write(5, b, 2);
    assert!(!shows(5), "what its smaller levels hold is not known");
    *copy.levels.lock().unwrap() = Some((crate::texture::Digest(1), parts.clone()));
    write(6, a, 0);
    write(6, b, 2);
    assert!(!shows(6), "of another filling");
    *copy.levels.lock().unwrap() = Some((held, parts));
    write(7, a, 0);
    write(7, b, 2);
    assert!(shows(7), "the same texture, as far as it is there");
    fill(b, 2);
    write(2, b, 0);
    assert!(!shows(2), "another texture");
    fill(a, 2);
    write(3, b, 0);
    assert!(!shows(3), "another texture, at both places");
    // The same place, viewed from another level, with another texture in
    // it by now: kept, unless it is asked.
    crate::soft::title_memory_soft(a, len, true);
    SAME_CHECKED_IN_TEST.set(Some(false));
    write(4, a, 1);
    assert!(shows(4), "as before");
    SAME_CHECKED_IN_TEST.set(Some(true));
    write(4, a, 2);
    assert!(!shows(4), "asked, and it is another");
    SAME_CHECKED_IN_TEST.set(None);
    crate::soft::title_memory_soft(a, 2 * len, false);
}

/// A copy made again without the levels the title let go of
/// (`crate::resource::shrink_held`): the slot that shows it, and one whose
/// view no queue knows of, go on showing the old one (never the gray
/// stand-in, never nothing), and the slot of the queue is looked at again.
#[test]
fn a_slot_shows_its_copy_until_the_smaller_one_is_there() {
    use windows::core::Interface;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_DECOMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    let _one = crate::watch::one_test_at_a_time();
    if host().is_none() || !show_known() || !wait_standin() || !crate::resource::held_only() {
        return;
    }
    // 512x512 BC7, ten levels, the largest last in memory.
    let resource = [3u32, 0, 0, 0, 512, 0, 512, 0xa_0001, 98, 1, 0, 0x105, 0, 0];
    let len = (crate::resource::placed_bytes(&resource).unwrap() as usize).next_multiple_of(64 << 10);
    let rest = crate::resource::placed_bytes_from(&resource, 2).unwrap() as usize;
    // SAFETY: memory of our own that stays.
    let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    crate::soft::title_memory_soft(at, len, true);
    let texture = crate::resource::texture_at(at as u64, &resource).unwrap();
    crate::resource::want_level(texture, 0);
    let copy = crate::resource::host_copy(texture).unwrap();
    assert_eq!(copy.base, 0);
    let began = std::time::Instant::now();
    while crate::pool::begun_before(&copy.texture).is_some() && began.elapsed().as_secs() < 20 {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    *copy.holds.lock().unwrap() = Some((0, crate::texture::Digest(7)));
    copy.filled_by(crate::watch::next_asking(), 0);
    let raw = copy.texture.as_raw();
    let heap = HostHeap::new(false, 16).unwrap();
    let mut slots = [[0u32; 8]; 8];
    let mut write = |index: u32, first: u32| {
        let handle = slots[index as usize].as_mut_ptr() as u64;
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[2], desc[4], desc[5]) = (98, 4, 5768, first, 10 - first);
        (desc[10], desc[11]) = (at as u32, (at as u64 >> 32) as u32);
        crate::descriptor::record(handle, View::Placed(false, resource, desc));
        heap.mirror(index, handle, false);
        record_key(handle)
    };
    // Slot 1 views the levels from 2 on; slot 2 all of them, and is in
    // no queue and among no spans (a table's, say).
    let keys = [write(1, 2), write(2, 0)];
    let shows = || [1, 2].map(|i| heap.made.get(i) == Some(keys[i as usize - 1]) && heap.kept_in(i).is_some_and(|k| k.as_raw() == raw));
    assert_eq!(shows(), [true, true]);
    heap.placed.lock().unwrap().forget(2);
    heap.textures.of(2).remove(2);
    let queued = |heap: &HostHeap| heap.textures.of(1).slots.contains_key(&1);
    for (index, write) in heap.texture_slots_due(u64::MAX, 8).0 {
        heap.texture_slot_done(index, write, None);
    }
    // The title gives the memory of the larger levels back.
    // SAFETY: whole pages of the memory above.
    unsafe { VirtualFree((at + rest.next_multiple_of(4096)) as *mut _, len - rest.next_multiple_of(4096), MEM_DECOMMIT) };
    let mapped = crate::texture::mapped_bytes(at as *const u8, crate::resource::placed_bytes(&resource).unwrap() as usize);
    assert!(mapped >= rest as u64 && mapped < len as u64, "{mapped} of {len}");
    drop(copy);
    // One look decides nothing, two a second apart do.
    let made = || crate::resource::host_copy_if_made(texture);
    std::thread::sleep(std::time::Duration::from_millis(520));
    crate::resource::shrink_held(u64::MAX);
    assert_eq!(made(), Some(raw as usize));
    std::thread::sleep(std::time::Duration::from_millis(1_050));
    crate::resource::shrink_held(u64::MAX);
    assert_eq!(made(), None, "to be made again at the next use");
    assert_eq!(shows(), [true, true], "what they showed");
    assert_eq!(heap.neutral_census(), (0, 0, 0));
    assert!(!queued(&heap));
    assert_eq!(heap.texture_slots_remapped(50), 1);
    assert!(queued(&heap), "looked at again");
    assert_eq!(shows(), [true, true]);
    // The new copy: the slot goes on with the old one until it is flipped.
    crate::resource::want_level(texture, 2);
    let less = crate::resource::host_copy(texture).unwrap();
    assert_eq!(less.base, 2);
    assert!(less.texture.as_raw() != raw);
    assert_eq!(shows(), [true, true]);
    crate::soft::title_memory_soft(at, len, false);
}

/// A slot whose upload has run, but whose memory is not mapped at that
/// moment, is in the queue again: nothing else would look at it.
#[test]
fn a_flip_that_finds_no_memory_puts_its_slot_back() {
    let Some(heap) = HostHeap::new(false, 8) else {
        return; // no host GPU
    };
    let slots = [[0u32; 8]; 1];
    let handle = slots[0].as_ptr() as u64;
    let mut desc = [0u32; 16];
    // (An address no test and no title has.)
    (desc[4], desc[5], desc[11]) = (0, 1, 0x7ff0);
    crate::descriptor::record(handle, View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc));
    let key = record_key(handle);
    heap.made.set(3, 0);
    let own = std::ptr::from_ref(&heap) as usize;
    let queued = || heap.textures.of(3).slots.contains_key(&3);
    assert!(!queued());
    FLIPS.lock().unwrap().push(Flip { after: 0, heap: own, index: 3, handle, key, late: Some(0), asked: 0 });
    assert_eq!(heap.texture_slots_flip(), 0);
    assert!(queued());
}

/// The slots gray for long are named, those at it for a moment are not.
#[cfg(feature = "diagnostics")]
#[test]
fn slots_gray_for_long_are_named() {
    let Some(heap) = HostHeap::new(false, 8) else {
        return; // no host GPU
    };
    let slots = [[0u32; 8]; 8];
    let at = |index: u32| Some(slots[index as usize].as_ptr() as u64);
    let mut desc = [0u32; 16];
    (desc[1], desc[4], desc[5], desc[10], desc[11]) = (4, 2, 5, 0x10000, 0x7ff1);
    crate::descriptor::record(at(3).unwrap(), View::Placed(false, [3, 0, 0, 0, 64, 0, 32, 0x7_0001, 98, 1, 0, 0x105, 0, 0], desc));
    heap.queue_texture(3, true, false, 7);
    let own = std::ptr::from_ref(&heap) as usize;
    let now = crate::host::now_ms() + 20_000;
    {
        let mut shown = NEUTRAL_SHOWN.lock().unwrap();
        shown.insert((own, 3), (now.saturating_sub(9_000), true));
        shown.insert((own, 4), (now.saturating_sub(1_000), true));
        shown.insert((own, 5), (now.saturating_sub(7_000), false));
    }
    {
        let named = heap.neutral_longest(8, now, at);
        assert_eq!(named.len(), 2, "{named:?}");
        assert!(named[0].starts_with("slot 3, ") && named[0].contains("at 0x7ff100010000, 64x32x1 levels 7 format 98, from level 2"), "{named:?}");
        assert!(named[0].contains("had shown a texture") && named[0].contains("in the queue: due at frame 0, written in 7"), "{named:?}");
        assert!(named[1].starts_with("slot 5, ") && named[1].contains("no view of ours") && named[1].contains("not in the queue"), "{named:?}");
        assert_eq!(heap.neutral_longest(1, now, at).len(), 1);
    }
    NEUTRAL_SHOWN.lock().unwrap().retain(|k, _| k.0 != own);
}

/// What was given the gray stand-in counts as having shown a texture only
/// if it had: not a slot that had shown a buffer.
#[test]
fn only_a_texture_shown_counts_as_one() {
    let slots = [[0u32; 8]; 2];
    let handle = |i: usize| slots[i].as_ptr() as u64;
    let texture = [3u32, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
    crate::descriptor::record(handle(0), View::Placed(false, texture, [0; 16]));
    let buffer = [1u32, 0, 0, 0, 256, 0, 1, 0x1_0001, 0, 1, 0, 0, 0, 0];
    crate::descriptor::record(handle(1), View::Placed(false, buffer, [0; 16]));
    assert!(texture_shown(record_key(handle(0))));
    assert!(!texture_shown(record_key(handle(1))));
    assert!(!texture_shown(0));
}

/// Gray stands for pictures; not for depths, distances, heights or
/// tables of numbers, nor for signed formats, whose middle is zero.
#[test]
fn gray_stands_for_pictures_not_for_data() {
    // BC1 to BC7 (no signed ones), 8-bit colours, 10:10:10:2, R11G11B10,
    // R9G9B9E5, BC6H, 16-bit float colours.
    for format in [71, 72, 74, 75, 77, 78, 80, 83, 95, 96, 98, 99, 28, 29, 87, 91, 49, 61, 24, 26, 67, 10, 11] {
        assert!(gray_fits(format), "{format}");
    }
    // R32_FLOAT and its wider kin, R16_FLOAT, R16G16_FLOAT, R16_UNORM,
    // R16G16_UNORM, depths as read, depths, signed ones.
    for format in [41, 16, 6, 2, 54, 34, 56, 35, 21, 46, 40, 20, 45, 55, 13, 37, 58, 31, 51, 63, 81, 84] {
        assert!(!gray_fits(format), "{format}");
    }
}

/// Which slots that would show nothing show gray: those of textures the
/// title fills, not its own null views, nor views made before their
/// texture has memory, nor buffers.
#[test]
fn only_textures_the_title_fills_wait_gray() {
    if !wait_standin() {
        return;
    }
    let placed = |address: u64, dimension: u32| {
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[10], desc[11]) = (98, 4, address as u32, (address >> 32) as u32);
        let resource = [dimension, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        View::Placed(false, resource, desc)
    };
    assert!(waits_gray(&placed(0x12_3456_0000, 3)));
    assert!(!waits_gray(&placed(0, 3)), "no memory yet");
    assert!(!waits_gray(&placed(0x12_3456_0000, 1)), "a buffer");
    assert!(!waits_gray(&View::Shader(0, None)), "the title's null view");
    assert!(!waits_gray(&View::Constant(0x1000, 256)), "a constant buffer");
}

/// A slot whose texture's memory went, or whose view a newer one of the
/// same memory made stale, shows the gray stand-in and not nothing; one
/// of a data format nothing.
#[test]
fn a_slot_unmade_shows_gray_not_black() {
    if host().is_none() || !wait_standin() || !standin_pictures() {
        return;
    }
    let heap = HostHeap::new(false, 16).unwrap();
    let stood = |format: u32| {
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[2], desc[5], desc[10]) = (format, 4, 5768, 1, 0x7000_0000);
        let resource = [3, 0, 0, 0, 256, 0, 256, 0x9_0001, format, 1, 0, 0x105, 0, 0];
        let mut slot = [0u32; 8];
        crate::descriptor::record(slot.as_mut_ptr() as u64, View::Placed(false, resource, desc));
        let key = record_key(slot.as_ptr() as u64);
        assert_ne!(key, 0);
        heap.made.set(3, key);
        heap.unmake_stale(9, vec![(3, key)]);
        assert_eq!(heap.made.get(3), Some(0));
        heap.kept_in(3).is_some()
    };
    assert!(stood(98), "BC7: gray");
    assert!(!stood(41), "R32_FLOAT: zeros");
}

/// Memory past the levels a slot's view shows is not its texture's.
#[test]
fn a_view_of_smaller_levels_is_not_told_of_memory_past_them() {
    let mut spans = Spans::default();
    spans.note(1, 0x10000, 0x50000, true);
    spans.shows(1, 3, 0x12000);
    spans.note(2, 0x10000, 0x50000, true);
    spans.shows(2, 0, 0x50000);
    assert_eq!(spans.slots_holding(0x11000, 0x11800), vec![1, 2]);
    assert_eq!(spans.slots_holding(0x20000, 0x21000), vec![2]);
    assert_eq!(spans.slots_in(0x20000, 0x21000), vec![2]);
    spans.forget(2);
    assert!(spans.slots_in(0x20000, 0x21000).is_empty());
    assert_eq!(spans.slots_in(0x0, 0x10001), vec![1]);
}

/// A texture filled with less than was mapped is looked at again, but
/// not for ever: memory that is shown and cannot be read ends it, and a
/// filling that got everything starts the count anew.
#[test]
fn a_short_filling_is_looked_at_again_a_few_times() {
    // An address no other test names.
    let start = 0x7fee_1234_0000u64;
    let pending = || super::SHORT.lock().unwrap().0.remove(&start);
    for _ in 0..super::SHORT_IN_A_ROW {
        super::read_short(start);
        assert!(pending());
    }
    super::read_short(start);
    assert!(!pending());
    super::read_all(start);
    super::read_short(start);
    assert!(pending());
    super::read_all(start);
}

/// A null texture UAV keeps the title's dimension (3D for the world's
/// wind field), and is 2D when the title names none.
#[test]
fn null_uavs_keep_the_titles_dimension() {
    let d = null_uav_desc(Some(8));
    assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
    // SAFETY: the member the dimension names.
    assert_eq!(unsafe { d.Anonymous.Texture3D.WSize }, u32::MAX);
    let d = null_uav_desc(Some(5));
    assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
    // SAFETY: the member the dimension names.
    assert_eq!(unsafe { d.Anonymous.Texture2DArray.ArraySize }, 1);
    let dimension = |d| null_uav_desc(d).ViewDimension;
    assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE1D);
    assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
    assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
    // Multisampled UAVs need a cap; they stay 2D.
    assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
}

/// What the texture code asks of the spans (levels on demand): where
/// the next texture starts inside a span, the lowest level a view of a
/// texture shows, and a texture's slots.
#[test]
fn spans_say_the_next_start_and_the_lowest_level_viewed() {
    let mut spans = Spans::default();
    // A 512x512 texture of 0x56000 bytes viewed from levels 3 and 1,
    // and the next one 0x6000 after it (run 188).
    spans.note(1, 0x1_0000, 0x1_0000 + 0x5_6000, true);
    spans.shows(1, 3, u64::MAX);
    spans.note(2, 0x1_0000, 0x1_0000 + 0x5_6000, true);
    spans.shows(2, 1, u64::MAX);
    spans.note(3, 0x1_6000, 0x1_6000 + 0x5_6000, true);
    assert_eq!(spans.next_start(0x1_0000, 0x1_0000 + 0x5_6000), Some(0x1_6000));
    assert_eq!(spans.next_start(0x1_6000, 0x1_6000 + 0x5_6000), None);
    assert_eq!(spans.first_viewed(0x1_0000), Some(1));
    assert_eq!(spans.first_viewed(0x1_6000), None);
    assert_eq!(spans.slots_at(0x1_0000), vec![1, 2]);
    // The view from level 1 goes: the texture is viewed from level 3.
    spans.forget(2);
    assert_eq!(spans.first_viewed(0x1_0000), Some(3));
}

/// Views of one placed texture are told from views of others by the
/// address and the resource description, not by what they show.
#[test]
fn views_of_one_placed_texture_are_told_by_address_and_description() {
    let texture = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
    let view = |resource: [u32; 14], first_mip: u32, address: u32| {
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[4], desc[5], desc[10], desc[11]) = (98, 4, first_mip, 8 - first_mip, address, 0xb);
        View::Placed(false, resource, desc)
    };
    let low = view(texture, 3, 0x1000_0000);
    // more mips of the same texture
    assert!(same_placed_texture(&low, &view(texture, 0, 0x1000_0000)));
    // another address, another description, a buffer, an unordered view
    assert!(!same_placed_texture(&low, &view(texture, 3, 0x2000_0000)));
    let mut wider = texture;
    wider[4] = 1024;
    assert!(!same_placed_texture(&low, &view(wider, 3, 0x1000_0000)));
    let mut buffer = texture;
    buffer[0] = 1;
    assert!(!same_placed_texture(&view(buffer, 3, 0x1000_0000), &view(buffer, 3, 0x1000_0000)));
    let View::Placed(_, resource, desc) = low.clone() else { unreachable!() };
    assert!(!same_placed_texture(&low, &View::Placed(true, resource, desc)));
    assert!(!same_placed_texture(&low, &View::Shader(0, None)));
}

/// A texture moved elsewhere is told from another of the same
/// description by bytes of both places: the same texture, another one,
/// memory that cannot be read or holds nothing yet (not known).
#[test]
fn a_moved_texture_is_told_by_its_bytes() {
    let bytes = 300_000u64;
    let texture: Vec<u8> = (0..bytes).map(|i| (i * 7 % 251) as u8 + 1).collect();
    // Three places: the texture, the texture again, and the texture with
    // its last (smallest) level changed.
    let mut memory = texture.clone();
    memory.extend(&texture);
    memory.extend(&texture);
    let last = memory.len() - 3;
    memory[last] ^= 0xff;
    let read = |memory: &[u8]| {
        let memory = memory.to_vec();
        move |at: u64, into: &mut [u8]| {
            let at = at as usize;
            match memory.get(at..at + into.len()) {
                Some(from) => {
                    into.copy_from_slice(from);
                    true
                }
                None => false,
            }
        }
    };
    assert_eq!(same_content(read(&memory), 0, bytes, bytes), Some(true));
    assert_eq!(same_content(read(&memory), 0, 2 * bytes, bytes), Some(false), "the small levels differ");
    assert_eq!(same_content(read(&memory), 0, 3 * bytes, bytes), None, "past what can be read");
    let zeros = vec![0u8; 2 * bytes as usize];
    assert_eq!(same_content(read(&zeros), 0, bytes, bytes), None, "nothing put there yet");
    // A small texture is compared whole.
    let mut small = vec![9u8; 2048];
    assert_eq!(same_content(read(&small), 0, 1024, 1024), Some(true));
    small[1500] = 8;
    assert_eq!(same_content(read(&small), 0, 1024, 1024), Some(false));
    // Moved: the same description at another address.
    let resource = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
    let view = |address: u32| {
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[10], desc[11]) = (98, 4, address, 0xb);
        View::Placed(false, resource, desc)
    };
    assert_eq!(kin(&view(0x1000_0000), &view(0x2000_0000)), Kin::Moved);
    let View::Placed(_, _, desc) = view(0x2000_0000) else { unreachable!() };
    assert_eq!(placed_address(&desc), 0xb_2000_0000);
}

/// A kept slot's copy is watched: intact while its last upload holds the
/// same bytes, not once another upload put others in it; one that shows
/// an older copy than its texture's is not watched.
#[test]
fn a_kept_copy_is_intact_until_it_is_filled_again() {
    let holds: std::sync::Arc<crate::resource::Holds> =
        std::sync::Arc::new(std::sync::Mutex::new(Some((0, crate::texture::Digest(7)))));
    let held = *holds.lock().unwrap();
    let kept = SafeKeep { shown: 1, new: 2, handle: 0, copy: Some((holds.clone(), held)), kept: true, at: 0, until: None };
    assert!(kept.intact());
    *holds.lock().unwrap() = Some((0, crate::texture::Digest(8)));
    assert!(!kept.intact(), "another texture's bytes went into the copy");
    *holds.lock().unwrap() = None;
    assert!(!kept.intact());
    assert!(SafeKeep { shown: 1, new: 2, handle: 0, copy: None, kept: true, at: 0, until: None }.intact());
}

/// A slot kept as another texture holds while its switch is on, its copy
/// is as it was and its time is not up; texture views have a shape,
/// buffer views none.
#[test]
fn a_slot_kept_as_another_texture_holds_for_its_time() {
    let other = SafeKeep { shown: 1, new: 2, handle: 0, copy: None, kept: true, at: 0, until: Some(1000) };
    // (`VICTORY_KEEP_OTHER` is off unless set.)
    assert_eq!(other.holds_now(10), keep_other());
    assert!(!other.holds_now(1000), "its time is up");
    let moved = SafeKeep { until: None, ..other };
    assert_eq!(moved.holds_now(5000), keep_moved());
    assert!(!SafeKeep { kept: false, ..moved }.holds_now(0));
    let resource = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
    let mut desc = [0u32; 16];
    (desc[0], desc[1]) = (98, 4);
    assert_eq!(view_shape(&View::Placed(false, resource, desc)), Some((98, 4)));
    assert_eq!(view_shape(&View::Placed(true, resource, desc)), None);
    let mut buffer = resource;
    buffer[0] = 1;
    assert_eq!(view_shape(&View::Placed(false, buffer, desc)), None);
    assert_eq!(view_shape(&View::Shader(0, Some([71, 4, 0, 0, 0, 0, 0, 0, 0, 0]))), Some((71, 4)));
}
/// The stand-in is gray; opaque by default, half transparent as before.
#[test]
fn the_stand_in_is_gray_and_opaque_or_half() {
    assert_eq!(standin_texel(true), [0x80, 0x80, 0x80, 0xff]);
    assert_eq!(standin_texel(false), [0x80; 4]);
}

#[test]
fn ranges_that_touch_are_one() {
    let mut ranges = vec![(40, 50), (30, 40), (35, 40), (10, 20), (45, 60), (60, 61), (1, 1)];
    join(&mut ranges);
    assert_eq!(ranges, [(1, 1), (10, 20), (30, 61)]);
    join(&mut ranges);
    assert_eq!(ranges.len(), 3);
}

/// A view's title address goes after the strides, at two dwords per
/// slot; a view that is no buffer's, and none, enter 0.
#[test]
fn view_addresses_follow_the_strides() {
    use victory_shader::emit::{SLOT_STRIDES_BYTES, SLOT_STRIDES_COUNT, VIEW_ADDRESSES};
    let mut table = vec![0xdead_beefu32; SLOT_STRIDES_BYTES as usize / 4];
    let data = table.as_mut_ptr() as usize;
    // A ray-tracing structure's view: its address in words 4 and 5.
    const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    let mut desc = [0u32; 10];
    (desc[1], desc[4], desc[5]) = (STRUCTURE, 0x1234_5600, 0x42);
    let view = View::Shader(0, Some(desc));
    assert_eq!(view_address(&view), Some(0x42_1234_5600));
    write_view_address(data, 7, Some(&view));
    write_view_address(data, 8, None);
    write_view_address(data, SLOT_STRIDES_COUNT - 1, Some(&view));
    // Past the table: nothing written.
    write_view_address(data, SLOT_STRIDES_COUNT, Some(&view));
    let at = VIEW_ADDRESSES as usize / 4;
    assert_eq!(table[at + 14..at + 18], [0x1234_5600, 0x42, 0, 0]);
    assert_eq!(table[at + 12..at + 14], [0xdead_beef; 2], "slot 6 untouched");
    let last = at + 2 * (SLOT_STRIDES_COUNT as usize - 1);
    let sizes = victory_shader::emit::VIEW_SIZES as usize / 4;
    assert_eq!(table[last..sizes], [0x1234_5600, 0x42]);
    assert_eq!(table[..at].iter().filter(|&&w| w != 0xdead_beef).count(), 0, "the strides untouched");
    // No buffer's view spans no bytes.
    assert_eq!(table[sizes + 6..sizes + 9], [0xdead_beef, 0, 0]);
    assert_eq!(table[sizes + SLOT_STRIDES_COUNT as usize - 1], 0);
}

/// The table's sizes are what `getDimensions` of the host's raw view
/// says: elements times their size, in whole dwords.
#[test]
fn view_sizes_count_the_bytes_of_the_views_elements() {
    use victory_shader::emit::{SLOT_STRIDES_BYTES, VIEW_SIZES};
    // SRV: format, dimension (buffer), mapping, pad, first element (two
    // words), count, stride, flags.
    let srv = |format, count, stride, flags| View::Shader(0, Some([format, 1, 0, 0, 3, 0, count, stride, flags, 0]));
    assert_eq!(view_size(&srv(0, 100, 80, 0)), 8000, "structured");
    assert_eq!(view_size(&srv(0, 3, 6, 0)), 20, "structured, rounded up to dwords");
    assert_eq!(view_size(&srv(39, 256, 0, 1)), 1024, "raw (R32_TYPELESS)");
    // UAV: format, dimension, first element (two words), count, stride, counter (two), flags.
    let uav = View::Unordered(0, 0, Some([0, 1, 0, 0, 64, 16, 0, 0, 0, 0]));
    assert_eq!(view_size(&uav), 1024, "structured UAV");
    assert_eq!(view_size(&View::Constant(0x1000, 256)), 256);
    let mut texture = [0u32; 10];
    texture[1] = 4; // TEXTURE2D
    assert_eq!(view_size(&View::Shader(0, Some(texture))), 0);
    let mut table = vec![0u32; SLOT_STRIDES_BYTES as usize / 4];
    write_view_address(table.as_mut_ptr() as usize, 5, Some(&srv(0, 100, 80, 0)));
    assert_eq!(table[VIEW_SIZES as usize / 4 + 5], 8000);
}

/// Typed buffer and texture views of integer formats, and UAVs, are marked
/// in the table of strides; float, normalized, raw and structured SRVs are not.
#[test]
fn integer_typed_buffer_views_are_marked_in_the_table_of_strides() {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED, VIEW_UAV};
    // Format, dimension (buffer), first element, count, stride, counter, flags.
    let uav = |format, stride, flags| View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
    assert_eq!(view_kind(&uav(12, 0, 0)), VIEW_UAV | VIEW_INTEGER, "R16G16B16A16_UINT");
    assert_eq!(view_kind(&uav(59, 0, 0)), VIEW_UAV | VIEW_INTEGER | VIEW_SIGNED, "R16_SINT");
    assert_eq!(view_kind(&uav(10, 0, 0)), VIEW_UAV, "R16G16B16A16_FLOAT");
    assert_eq!(view_kind(&uav(58, 0, 0)), VIEW_UAV, "R16_SNORM");
    assert_eq!(view_kind(&uav(39, 0, 1)), VIEW_UAV, "raw");
    assert_eq!(view_kind(&uav(0, 16, 0)), VIEW_UAV, "structured");
    assert_eq!(view_stride(&uav(12, 0, 0)), Some(8));

    // Texture SRVs and UAVs (e.g. terrain indirection R16_UINT = 57, feedback R32_UINT = 42).
    let tex_srv = |format| View::Shader(0, Some([format, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
    let tex_uav = |format| View::Unordered(0, 0, Some([format, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
    assert_eq!(view_kind(&tex_srv(57)), VIEW_INTEGER, "Texture2D R16_UINT SRV");
    assert_eq!(view_kind(&tex_srv(43)), VIEW_INTEGER | VIEW_SIGNED, "Texture2D R32_SINT SRV");
    assert_eq!(view_kind(&tex_srv(28)), 0, "Texture2D R8G8B8A8_UNORM SRV");
    assert_eq!(view_kind(&tex_uav(57)), VIEW_UAV | VIEW_INTEGER, "RWTexture2D R16_UINT UAV");
    assert_eq!(view_kind(&tex_uav(42)), VIEW_UAV | VIEW_INTEGER, "RWTexture2D R32_UINT UAV");
    assert_eq!(view_kind(&tex_uav(59)), VIEW_UAV | VIEW_INTEGER | VIEW_SIGNED, "RWTexture2D R16_SINT UAV");
    assert_eq!(view_kind(&tex_uav(28)), VIEW_UAV, "RWTexture2D R8G8B8A8_UNORM UAV");

    // Placed textures inherit resource[8] when desc[0] == 0.
    let mut res = [0u32; 14];
    res[0] = 3; // TEXTURE2D
    res[8] = 57; // R16_UINT
    let placed_srv = View::Placed(false, res, [0; 16]);
    let placed_uav = View::Placed(true, res, [0; 16]);
    assert_eq!(view_kind(&placed_srv), VIEW_INTEGER, "Placed Texture2D R16_UINT SRV");
    assert_eq!(view_kind(&placed_uav), VIEW_UAV | VIEW_INTEGER, "Placed Texture2D R16_UINT UAV");
}

/// What may stand for a texture that is not there yet: one of its kind in
/// another place or size; another one only if asked; nothing a shader
/// cannot read in its place.
#[test]
fn a_slot_shows_on_what_can_stand_for_its_new_texture() {
    let texture = [3, 0, 0, 0, 512, 0, 256, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
    let view = |resource: [u32; 14], format: u32, dimension: u32, address: u32| {
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[10], desc[11]) = (format, dimension, address, 0xb);
        View::Placed(false, resource, desc)
    };
    let old = view(texture, 98, 4, 0x1000_0000);
    let mut twice = texture;
    (twice[4], twice[6], twice[7]) = (1024, 512, 0x9_0001);
    let mut square = texture;
    square[6] = 512;
    let mut buffer = texture;
    buffer[0] = 1;
    assert_eq!(kin(&old, &view(texture, 98, 4, 0x1000_0000)), Kin::Same);
    assert_eq!(kin(&old, &view(texture, 98, 4, 0x2000_0000)), Kin::Moved);
    assert_eq!(kin(&old, &view(twice, 98, 4, 0x2000_0000)), Kin::Sized);
    assert_eq!(kin(&old, &view(square, 98, 4, 0x2000_0000)), Kin::Other);
    assert_eq!(kin(&old, &view(twice, 83, 4, 0x2000_0000)), Kin::Other);
    assert_eq!(kin(&old, &view(texture, 98, 9, 0x2000_0000)), Kin::None);
    assert_eq!(kin(&old, &view(buffer, 98, 1, 0x2000_0000)), Kin::None);
    for (kin, kept) in [(Kin::Same, [true; 3]), (Kin::Moved, [false, true, true]), (Kin::Sized, [false, true, true]), (Kin::Other, [false, false, true]), (Kin::None, [false; 3])] {
        assert_eq!([0, 1, 2].map(|keep| kin.kept(keep)), kept, "{kin:?}");
    }
    // `DXGI_FORMAT_UNKNOWN` (0) inherits the resource's format (`resource[8]`):
    // a BC5 normal map (83) and a BC7 albedo (98) must NOT match as `Kin::Sized`
    // or share the same `view_shape`.
    let mut bc5 = twice;
    bc5[8] = 83;
    let bc7_inherit = view(texture, 0, 4, 0x1000_0000);
    let bc5_inherit = view(bc5, 0, 4, 0x2000_0000);
    assert_eq!(kin(&bc7_inherit, &bc5_inherit), Kin::Other);
    assert_ne!(view_shape(&bc7_inherit), view_shape(&bc5_inherit));
    assert!(!keeps_shown(Kin::Sized));
}

#[test]
fn texture_queue_reserves_fresh_slots_under_again_backlog() {
    let again: Vec<(u64, u32, u64)> = (0..100).map(|i| (0, i, i as u64)).collect();
    let fresh: Vec<(u64, u32, u64)> = (100..120).map(|i| (0, i, i as u64)).collect();
    let picked = TextureQueue::in_order([again, fresh], 16);
    assert_eq!(picked.len(), 16);
    let fresh_count = picked.iter().filter(|&&(idx, _)| idx >= 100).count();
    assert_eq!(fresh_count, 8, "fresh textures must get at least half of max under an again backlog");
}

/// A constant buffer view larger than the host takes is cut to what it
/// takes: the device, which such a view removes, stays.
#[test]
fn an_oversized_constant_buffer_view_leaves_the_device_alive() {
    let Some(host) = host() else {
        return; // no host GPU
    };
    let Some(heap) = HostHeap::new(false, 4) else {
        return;
    };
    // SAFETY: a plain device query.
    let alive = || unsafe { host.device.GetDeviceRemovedReason() }.is_ok();
    // Made first: an allocation that fails on a removed device must not
    // end the test early.
    let (buffer, _) = host.upload_buffer(1 << 20).expect("an upload buffer");
    let memory = vec![0u8; 2 << 20];
    let at = (memory.as_ptr() as u64).next_multiple_of(64 << 10);
    for size in [969_472u32, 896_256] {
        assert!(make(&View::Constant(at, size), heap.cpu(0)).is_some());
        assert!(alive(), "a view of {size} bytes");
    }
    // SAFETY: a live upload buffer.
    heap.constant_at(1, &buffer, unsafe { buffer.GetGPUVirtualAddress() }, 969_472, None);
    assert!(alive(), "a view of the list's own memory");
    assert_eq!(constant_bytes(480), 512);
    assert_eq!(constant_bytes(64 << 10), 64 << 10);
    assert_eq!(constant_bytes(u32::MAX), 64 << 10);
}

/// A null 3D UAV made on the real device leaves it alive.
#[test]
fn null_3d_uav_is_accepted_by_the_device() {
    let Some(host) = host() else {
        return; // no host GPU
    };
    let Some(heap) = HostHeap::new(false, 4) else {
        return;
    };
    let view = View::Unordered(0, 0, Some([28, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
    null_for(&view, heap.cpu(0));
    // SAFETY: a plain device query.
    assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
}

/// Dynamic slots stay taken until given back, and runs do not wrap.
#[test]
fn a_structured_view_made_raw_passes_the_host_check() {
    // 100 elements of 20 bytes from element 8, in a copy that starts 32
    // bytes before the view's memory: bytes 192..2192.
    let (first, count) = raw_window(32, 8, 100, 20).unwrap();
    assert_eq!((first, count), (48, 500));
    assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 4096));
    // the format a raw view must name; the structured one's is refused
    assert!(!buffer_view_ok(DXGI_FORMAT_UNKNOWN, first, count, 0, true, 4096));
    // past the buffer, not on 16 bytes, no elements
    assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 2000));
    assert!(raw_window(4, 0, 100, 20).is_none());
    assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 0, 0, 0, true, 4096));
    // a structured view the host takes as it is
    assert!(buffer_view_ok(DXGI_FORMAT_UNKNOWN, 1, 10, 12, false, 4096));
}

/// The raw twin of a view shows the same bytes: typed and structured ones
/// that begin on 16 bytes, whole dwords, none past the buffer.
#[test]
fn raw_twins_show_the_views_bytes() {
    let (u16s, u32s, none) = (DXGI_FORMAT(57), DXGI_FORMAT(42), DXGI_FORMAT_UNKNOWN);
    assert_eq!(twin_window(u32s, 4, 10, 0, false, 4096), Some((4, 10, 0)));
    assert_eq!(twin_window(u16s, 8, 7, 0, false, 4096), Some((4, 4, 0)));
    // the last dword would reach past the buffer
    assert_eq!(twin_window(u16s, 8, 7, 0, false, 30), Some((4, 3, 0)));
    assert_eq!(twin_window(none, 2, 3, 24, false, 4096), Some((12, 18, 0)));
    assert_eq!(twin_window(DXGI_FORMAT_R32_TYPELESS, 8, 5, 0, true, 4096), Some((8, 5, 0)));
    // where no raw view begins: from the 16 bytes below
    assert_eq!(twin_window(none, 1, 3, 24, false, 4096), Some((4, 20, 8)));
    assert_eq!(twin_window(u32s, 1, 10, 0, false, 4096), Some((0, 11, 4)));
    assert_eq!(twin_window(u32s, 1, 10, 0, false, 4), None);
}

/// A view that shows no resource has no size, whatever its description
/// says: the title reads another as a buffer being there.
#[test]
fn a_null_view_has_no_size_in_a_table() {
    let mut desc = [0u32; 10];
    // A raw buffer view of 100 elements (R32_TYPELESS, a buffer, the
    // plain mapping; first element 0; raw).
    (desc[0], desc[1], desc[2]) = (39, 1, 0x1688);
    (desc[6], desc[8]) = (100, 1);
    let view = View::Shader(0, Some(desc));
    assert_eq!(view_size(&view), 400);
    assert_eq!(shown_size(&view, true), 400);
    assert_eq!(shown_size(&view, false), 0);
}

/// What a slot is made as is made beside the heap and copied in whole: the
/// slot's descriptor is the one the view has, and each thread makes its
/// own.
#[test]
fn views_are_made_beside_the_heap_and_copied_in() {
    let Some(host) = host() else {
        return; // no host GPU here
    };
    let Some(heap) = HostHeap::new(false, 4) else {
        return;
    };
    let (Some(a), Some(b)) = (staged(false, 0), staged(false, 1)) else {
        return;
    };
    assert_ne!(a.ptr, b.ptr);
    assert_ne!(Some(a.ptr), std::thread::spawn(|| staged(false, 0).map(|h| h.ptr)).join().unwrap());
    let (buffer, _) = host.shared_buffer(1 << 16).unwrap();
    let index = heap.dynamic(1).unwrap();
    let bytes = |at: D3D12_CPU_DESCRIPTOR_HANDLE| {
        let mut bytes = [0u8; 32];
        crate::host::read_into(at.ptr as *const u8, &mut bytes).then_some(bytes)
    };
    // Descriptors are the driver's own: a copy holds the bytes made
    // beside the heap (WARP's point to an object of their own, made anew
    // each time), or those of the same view made in place (AMD's name
    // the slot they are in, and change as they are copied in).
    let copied_as_made = |made_in_place: &dyn Fn()| {
        let (slot, beside) = (bytes(heap.cpu(index)), bytes(staged(false, 0).unwrap()));
        made_in_place();
        slot == beside || slot == bytes(heap.cpu(index))
    };
    heap.raw_at(index, &buffer, 64, 1024);
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 64 / 4,
                NumElements: 1024 / 4,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            },
        },
    };
    // SAFETY: a slot of our heap and a live buffer covering the range.
    let raw = || unsafe { host.device.CreateShaderResourceView(&buffer, Some(&desc), heap.cpu(index)) };
    assert!(copied_as_made(&raw), "copied as it was made");
    heap.null_raw_at(index);
    assert!(copied_as_made(&|| null_buffer_view(heap.cpu(index))), "another view since, copied as it was made");
    // SAFETY: a plain query.
    assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
}

/// A raw view moved on by some dwords says so in its descriptor, on a
/// card whose descriptors are what we take them for; on another nothing
/// is changed.
#[test]
fn a_raw_view_is_moved_only_where_its_descriptor_says_where_it_is() {
    let (Some(host), Some(at)) = (host(), staged(false, 1)) else {
        return; // no host GPU here
    };
    let (buffer, _) = host.shared_buffer(1 << 16).unwrap();
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 8,
                NumElements: 100,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            },
        },
    };
    // SAFETY: this thread's slot, a live buffer.
    let start = unsafe {
        host.device.CreateShaderResourceView(&buffer, Some(&desc), at);
        buffer.GetGPUVirtualAddress() + 32
    };
    let words = || {
        let mut bytes = [0u8; 32];
        assert!(crate::host::read_into(at.ptr as *const u8, &mut bytes));
        bytes
    };
    let before = words();
    assert!(!move_raw(at, start + 16, 400, 8), "another address");
    assert!(!move_raw(at, start, 404, 8), "another size");
    assert!(!move_raw(at, start, 400, 400), "nothing left");
    assert_eq!(words(), before);
    if move_raw(at, start, 400, 8) {
        let moved = words();
        if before[..8] == start.to_le_bytes() && before[8..12] == 400u32.to_le_bytes() {
            assert_eq!(moved[..8], (start + 8).to_le_bytes());
            assert_eq!(moved[8..12], 392u32.to_le_bytes());
            assert_eq!(moved[12..], before[12..]);
        } else {
            // (Another layout, found by `raw_layout`.)
            assert_ne!(moved, before);
        }
    } else {
        assert_eq!(words(), before);
    }
}

/// Views that begin where no host view can: raw ones off 16 bytes,
/// structured ones off their elements (and off 16 bytes, where they are
/// made raw), typed ones off theirs.
#[test]
fn views_off_their_elements_are_told() {
    // the colour table bakes' parameter block: raw, 8 bytes into its window
    assert!(off_elements(8, 0, true, 4, true));
    assert!(!off_elements(0, 0, true, 4, true));
    assert!(!off_elements(48, 0, true, 4, true));
    // 456-byte elements: at one of them, on 16 bytes, at neither
    assert!(!off_elements(456, 456, false, 0, true));
    assert!(!off_elements(32, 456, false, 0, true));
    assert!(off_elements(100, 456, false, 0, true));
    // A typed view of 12-byte elements on 16 bytes and not on an element.
    assert!(off_elements(23_702_896, 0, false, 12, true));
    assert!(!off_elements(48, 0, false, 12, true));
    assert!(!off_elements(12, 0, false, 4, true));
    assert!(off_elements(12, 0, false, 8, true));
    // With no raw twin, a structured view is read as raw at its own slot.
    assert!(off_elements(56, 56, false, 0, false));
    assert!(!off_elements(56, 56, false, 0, true));
    assert!(!off_elements(112, 56, false, 0, false));
}

/// Such a view is made on a copy of its own bytes, and that copy is the one
/// brought up to date for it; another's is its buffer's.
#[test]
fn views_off_their_elements_get_a_copy_of_their_bytes() {
    let Some(host) = host() else {
        return; // no host GPU here
    };
    let memory = vec![0u64; 1 << 13];
    let start = (memory.as_ptr() as u64).next_multiple_of(4096);
    // SAFETY: a plain CPU-side heap of one view.
    let cpu: ID3D12DescriptorHeap = unsafe {
        host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 1,
            ..Default::default()
        })
    }
    .unwrap();
    // SAFETY: a live heap.
    let at = unsafe { cpu.GetCPUDescriptorHandleForHeapStart() };
    // Memory placed at `address`, seen as the title passes it: raw, 32
    // dwords, or four 456-byte elements.
    let view = |address: u64, raw: bool| {
        let resource: [u32; 14] = [1, 0, 0, 0, 4 * 456, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
        let mut desc = [0u32; 16];
        let words = if raw {
            [39, 1, 5768, 0, 0, 0, 32, 0, 1, 0]
        } else {
            [0, 1, 5768, 0, 0, 0, 4, 456, 0, 0]
        };
        desc[..10].copy_from_slice(&words);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        View::Placed(false, resource, desc)
    };
    let width = |v: &View| {
        let made = make(v, at).expect("a view").expect("a buffer");
        // SAFETY: a live buffer.
        unsafe { made.GetDesc() }.Width
    };
    for (off, raw, len) in [(8, true, 128u64), (8, false, 4 * 456)] {
        let v = view(start + off, raw);
        assert!(width(&v) >= len.next_multiple_of(256));
        let (copy, address, bytes) = buffer_copy(&v).unwrap();
        assert_eq!((copy.span(), address, bytes), ((start + off, len), start + off, len));
    }
    // Register the backing range so the host copy starts at `start`,
    // independent of the loose memory window that contains the allocation.
    let mut v = view(start, false);
    let View::Placed(_, _, desc) = &mut v else { unreachable!() };
    desc[4] = 1; // FirstElement, at byte offset 456 in the copy
    desc[6] = 3; // NumElements
    let key = start as usize;
    crate::shadow::register(key, start, 4 * 456);
    let made = make(&v, at);
    let refreshed = buffer_copy(&v);
    crate::shadow::unregister(key, start);
    let made = made.expect("a view").expect("a buffer");
    let (copy, address, bytes) = refreshed.unwrap();
    assert_eq!((address, bytes), (start + 456, 3 * 456));
    assert_eq!(made, copy.buffer, "the descriptor and refresh share a copy");
    if victory_shader::emit::raw_views() == 0 {
        assert_eq!(copy.span(), (address, bytes));
        eprintln!("the structured slot without a raw twin uses a view-relative copy");
    } else {
        assert_eq!(copy.span(), (start, 4 * 456));
    }
    for (off, raw) in [(16, true), (32, false)] {
        let v = view(start + off, raw);
        let (copy, ..) = buffer_copy(&v).unwrap();
        assert_ne!(copy.span().0, start + off, "its buffer's copy");
        // SAFETY: a live buffer.
        assert_eq!(width(&v), unsafe { copy.buffer.GetDesc() }.Width);
    }
}

/// The queue of textures picked by index serves the slots looked at
/// before first, then the newest write and the oldest in turns; a
/// slot whose memory is not there is looked at again after
/// 1, 2, 4 frames up to the limit; and what the pass reports about a
/// slot written again meanwhile is dropped.
#[test]
fn the_texture_queue_serves_the_newest_writes_first() {
    let mut q = TextureQueue::default();
    // Slots 10..18 written in frames 1..9, slot 5 last.
    for i in 0..8u32 {
        q.written(10 + i, u64::from(i) + 1, 0, false);
    }
    q.written(5, 9, 0, false);
    let order: Vec<u32> = q.due(9, 100).into_iter().map(|d| d.0).collect();
    // newest, oldest, newest, oldest, and so on
    assert_eq!(order, [5, 10, 17, 11, 16, 12, 15, 13, 14]);
    assert_eq!(q.due(9, 2).len(), 2);
    assert_eq!(q.census(9), [9, 9, 0, 0, 8]);
    // Slot 17's memory is not mapped: again next frame, then in 2, 4, 4.
    let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
    let w17 = write(&q, 17);
    let mut frame = 9;
    for wait in [1, 2, 4, 4] {
        q.later(17, w17, frame, 4);
        assert!(!q.due(frame + wait - 1, 100).iter().any(|d| d.0 == 17));
        frame += wait;
        // Due again, and ahead of every slot never looked at.
        assert_eq!(q.due(frame, 100)[0].0, 17);
    }
    assert_eq!(q.census(9)[2], 1);
    q.done(17, w17);
    assert!(!q.due(u64::MAX, 100).iter().any(|d| d.0 == 17));
    // Uploaded with part of its memory there: kept, with what was there.
    let w16 = write(&q, 16);
    q.partly(16, w16, 12, 4096);
    assert_eq!(q.mapped(16), 4096);
    assert_eq!(q.due(12, 100)[0].0, 16);
    // The title writes slot 16 again while the pass works on it: what
    // the pass then says about the old write changes nothing.
    q.written(16, 13, 0, false);
    q.done(16, w16);
    q.later(16, w16, 13, 4);
    assert_eq!(q.mapped(16), 0);
    assert_eq!(q.due(13, 100)[0].0, 16);
    // A draw that makes the host slot (`seen`) keeps what the queue knows,
    let w15 = write(&q, 15);
    q.partly(15, w15, 20, 8192);
    q.written(15, 14, 0, true);
    assert_eq!(q.mapped(15), 8192);
    // and queues a slot the queue did not hold.
    q.written(99, 14, 0, true);
    assert!(q.due(14, 100).iter().any(|d| d.0 == 99));
    // A write due later (a table's slot) is not handed out before.
    q.written(98, 14, 16, false);
    assert!(!q.due(15, 100).iter().any(|d| d.0 == 98));
    assert!(q.due(16, 100).iter().any(|d| d.0 == 98));
}

/// The queue in shards serves what one queue would, in the same order,
/// with the same census, through writes, looks that found nothing,
/// uploads and slots held for lack of room.
#[test]
fn the_texture_queue_in_shards_serves_as_one_queue() {
    let queued = std::sync::Arc::new(Queued::new(4096));
    let shards = TextureShards::with_bits(&queued, TextureShards::BITS);
    let mut one = TextureQueue::default();
    // Slots side by side and far apart, written in turns over frames.
    let slots: Vec<u32> = (0..40u32).map(|i| if i % 2 == 0 { 100 + i } else { 3000 - 7 * i }).collect();
    for (k, &slot) in slots.iter().enumerate() {
        let frame = 1 + k as u64 / 4;
        one.written(slot, frame, 0, false);
        shards.of(slot).written(slot, frame, 0, false);
    }
    assert_eq!(shards.writes(), slots.len() as u64);
    assert_eq!(shards.due(20, 1000), (one.due(20, 1000), one.census(20)));
    assert_eq!(shards.due(20, 7).0, one.due(20, 7));
    // What the pass reports: a look that found nothing, an upload in
    // part, one whole, a slot held back.
    let due = one.due(20, 1000);
    for (n, &(slot, write)) in due.iter().enumerate() {
        match n % 4 {
            0 => {
                one.later(slot, write, 20, 8);
                shards.of(slot).later(slot, write, 20, 8);
            }
            1 => {
                one.partly(slot, write, 22, 4096);
                shards.of(slot).partly(slot, write, 22, 4096);
            }
            2 => {
                one.done(slot, write);
                shards.of(slot).done(slot, write);
            }
            _ => {
                one.hold(slot, write, 100);
                shards.of(slot).hold(slot, write, 100);
            }
        }
    }
    for frame in [20, 21, 22, 30] {
        assert_eq!(shards.due(frame, 1000), (one.due(frame, 1000), one.census(frame)), "frame {frame}");
    }
    let mut back = 0;
    shards.each(|t| back += t.room(30));
    assert_eq!(back, one.room(30));
    assert_eq!(shards.due(30, 1000), (one.due(30, 1000), one.census(30)));
    // Every slot in the queue is known to be there, wherever its shard.
    assert!(slots.iter().all(|&s| queued.may(s) == one.slots.contains_key(&s)));
}

/// Slots held back for lack of room on the card are not handed out
/// until their frame, keep their place, are not counted as waiting
/// for their memory, and all come back at once when the card has room;
/// a slot written again meanwhile is the title's new write.
#[test]
fn slots_held_for_lack_of_room_come_back_when_there_is_room() {
    let mut q = TextureQueue::default();
    for i in 0..4u32 {
        q.written(20 + i, 1, 0, false);
    }
    let due = q.due(1, 100);
    assert_eq!(due.len(), 4);
    // The card is full: slots 20 and 21 are held back until frame 101.
    for &(index, write) in due.iter().filter(|d| d.0 < 22) {
        q.hold(index, write, 101);
    }
    let now: Vec<u32> = q.due(2, 100).into_iter().map(|d| d.0).collect();
    assert!(!now.contains(&20) && !now.contains(&21));
    assert!(now.contains(&22) && now.contains(&23));
    assert_eq!(q.census(2)[2], 0, "held slots do not wait for their memory");
    // Due again at their frame, in the order they had.
    assert_eq!(q.due(101, 100), due);
    // Slot 21 is written again while held: due as written.
    q.written(21, 3, 0, false);
    assert!(q.due(3, 100).iter().any(|d| d.0 == 21));
    // Room again at frame 5: slot 20 is due at once, and only it was
    // still held as it was.
    assert_eq!(q.room(5), 1);
    assert!(q.due(5, 100).iter().any(|d| d.0 == 20));
    assert_eq!(q.room(6), 0);
}

/// A slot handed back to the lists by the pass beside them is theirs to
/// serve while it is in the queue as that write and due; not once
/// another pass served it, put it off, or the title wrote it again.
#[test]
fn a_slot_handed_back_is_due_as_its_write_until_served_or_written() {
    let mut q = TextureQueue::default();
    q.written(4, 1, 1, false);
    q.written(5, 1, 1, false);
    q.written(6, 1, 1, false);
    let due = q.due(1, 10);
    let write = |slot: u32| due.iter().find(|d| d.0 == slot).unwrap().1;
    assert!(q.due_as(4, write(4), 1) && !q.due_as(4, write(4), 0));
    assert_eq!((q.due_by(4, 1), q.due_by(4, 0), q.due_by(400, 9)), (Some(write(4)), None, None));
    q.done(4, write(4));
    assert!(!q.due_as(4, write(4), 1));
    q.later(5, write(5), 1, 16);
    assert!(!q.due_as(5, write(5), 1) && q.due_as(5, write(5), 2));
    q.written(6, 2, 2, false);
    assert!(!q.due_as(6, write(6), 2));
}

/// A slot whose look found its memory away is looked at next by the
/// clock (a timed look, for `crate::texlate`'s count of what only such
/// looks find), until news of it (memory mapped under it, a write)
/// makes the next look one that news asked for.
#[test]
fn a_look_after_one_that_found_the_memory_away_is_a_timed_one_until_news() {
    let mut q = TextureQueue::default();
    q.written(7, 1, 1, false);
    let (_, waited, _, looked) = q.since(7).unwrap();
    assert!(!waited && !looked, "the first look is the write's");
    let write = q.due(1, 8)[0].1;
    q.later(7, write, 1, 16);
    let (_, waited, _, looked) = q.since(7).unwrap();
    assert!(waited && looked);
    // Memory mapped under it: woken, still counted as having waited.
    q.changed(7, 2, 3);
    let (_, waited, _, looked) = q.since(7).unwrap();
    assert!(waited && !looked);
}

/// A slot uploaded whole that waits for a look again is neither a slot
/// waiting for its memory (in the census or for `crate::texlate`) nor
/// one whose wait a new write goes on with: that write's wait is its
/// own. Its look, if it finds the texture changed, is not timed.
#[test]
fn a_slot_looked_at_again_after_its_upload_did_not_wait_for_its_memory() {
    let mut q = TextureQueue::default();
    q.written(7, 1, 1, false);
    let write = q.due(1, 8)[0].1;
    q.recheck(7, write, 5, (0x1000, 0x100), 0xabcd, 0, 1);
    assert_eq!(q.census(9)[2], 0, "not waiting for its memory");
    let (since, waited, _, looked) = q.since(7).unwrap();
    assert!(since == 0 && !waited && !looked);
    // Written again: a wait of its own, never waited for memory.
    q.written(7, 6, 6, false);
    let (_, waited, _, _) = q.since(7).unwrap();
    assert!(!waited);
    // A slot that waited for its memory still says so.
    q.written(8, 1, 1, false);
    let write = q.due(1, 8).iter().find(|d| d.0 == 8).unwrap().1;
    q.later(8, write, 1, 16);
    assert_eq!(q.census(9)[2], 1);
}

/// Textures of which only the smallest levels are held, packed into
/// one another's address range (the three of run 188: 0x2c000 bytes
/// each at full size, their starts 0x2000 and 0x4000 apart): writing
/// any of them, in any order and again, leaves the others.
#[test]
fn packed_neighbours_stay() {
    let mut spans = Spans::default();
    assert_eq!(spans.rule, Rule::Start);
    let at = 0xb_86bf_8000u64;
    let (a, b, c) = (at, at + 0x2000, at + 0x6000);
    assert!(spans.note(105_998, a, a + 0x2c000, true).is_empty());
    assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
    assert!(spans.note(108_521, c, c + 0x2c000, true).is_empty());
    // The first written again (as a title does when levels arrive),
    // from another slot too: its span reaches over the other two.
    assert!(spans.note(7, a, a + 0x2c000, true).is_empty());
    assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
    let mut all = spans.slots_in(0, u64::MAX);
    all.sort_unstable();
    assert_eq!(all, [7, 105_998, 106_004, 108_521]);
    // A draw makes a slot of the second texture: it is one of them.
    assert!(spans.note(9, b, b + 0x2c000, false).is_empty());
    assert_eq!(spans.by_slot.get(&9), Some(&b));
}

/// A texture written where another starts replaces it: at the same
/// address with another length, or inside the block of its smallest
/// levels. The packed neighbours of the one replaced stay.
#[test]
fn a_texture_written_at_the_start_of_another_replaces_it() {
    let mut spans = Spans::default();
    let at = 0x7_0000_0000u64;
    assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
    assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
    // Another length from the same start: slot 1 is stale, slot 2 not.
    assert_eq!(spans.note(3, at, at + 0xb000, true), [1]);
    // A start inside the first 4 KiB of slot 3's texture: stale too.
    assert_eq!(spans.note(4, at + 0x800, at + 0x1800, true), [3]);
    // And the other way: a texture that starts just before one.
    assert_eq!(spans.note(5, at + 0x1800, at + 0x4800, true), [2]);
    let mut left = spans.slots_in(0, u64::MAX);
    left.sort_unstable();
    assert_eq!(left, [4, 5]);
    // Exactly 4 KiB apart: both there.
    assert!(spans.note(6, at + 0x2800, at + 0x3800, true).is_empty());
    // A draw's view that clashes is left out, and nothing is stale.
    assert!(spans.note(8, at + 0x900, at + 0x2900, false).is_empty());
    assert_eq!(spans.by_slot.get(&8), None);
    assert_eq!(spans.by_slot.len(), 3);
}

/// Textures smaller than a block packed side by side in it (slots 11863
/// and 11931 of play-20261128-012153, 0x300 bytes each, 0xd00 apart):
/// writing either, in any order and again, leaves the other. Under the
/// old rule (`VICTORY_STALE_TEXTURES=head`) each made the other stale.
#[test]
fn small_textures_beside_one_another_in_a_block_stay() {
    let (a, b) = (0xb_4945_e300u64, 0xb_4945_f000u64);
    let mut spans = Spans::default();
    for _ in 0..3 {
        assert!(spans.note(11_863, a, a + 0x300, true).is_empty());
        assert!(spans.note(11_931, b, b + 0x300, true).is_empty());
    }
    let mut all = spans.slots_in(0, u64::MAX);
    all.sort_unstable();
    assert_eq!(all, [11_863, 11_931]);
    // One that does overlap the first still replaces it.
    assert_eq!(spans.note(7, a + 0x100, a + 0x400, true), [11_863]);
    let mut head = Spans { rule: Rule::Head, ..Default::default() };
    assert!(head.note(11_863, a, a + 0x300, true).is_empty());
    assert_eq!(head.note(11_931, b, b + 0x300, true), [11_863]);
    assert_eq!(head.note(11_863, a, a + 0x300, true), [11_931]);
}

/// Views at address 0 (no memory placed yet) have no span: they make
/// nothing stale, and nothing makes them stale. (Run
/// play-20261128-012153: slots 501 to 509, each such view written made
/// the one before it null.)
#[test]
fn views_at_address_zero_have_no_span() {
    for rule in [Rule::Start, Rule::Head, Rule::Overlap] {
        let mut spans = Spans { rule, ..Default::default() };
        assert!(spans.note(501, 0, 0x40_0000, true).is_empty());
        assert!(spans.note(502, 0, 0x60_0000, true).is_empty());
        assert!(spans.note(503, 0, 0x4000, true).is_empty());
        assert!(spans.by_slot.is_empty() && spans.by_start.is_empty(), "{rule:?}");
        // A slot that had a span and is written with such a view leaves it.
        assert!(spans.note(504, 0x10000, 0x20000, true).is_empty());
        assert!(spans.note(504, 0, 0x20000, true).is_empty());
        assert!(spans.by_slot.is_empty(), "{rule:?}");
    }
}

/// A slot written with another texture leaves its old span; the same
/// view written again changes nothing.
#[test]
fn a_slot_rewritten_moves_to_its_new_span() {
    let mut spans = Spans::default();
    assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
    assert!(spans.note(2, 0x12000, 0x3e000, true).is_empty());
    assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
    assert_eq!(spans.slots_in(0x10000, 0x10001), [1]);
    // Slot 1 now views a texture far away.
    assert!(spans.note(1, 0x90000, 0x91000, true).is_empty());
    assert_eq!(spans.slots_in(0x10000, 0x10001), [] as [u32; 0]);
    assert_eq!(spans.slots_in(0x12000, 0x12001), [2]);
    assert_eq!(spans.slots_in(0x90000, 0x90001), [1]);
    spans.forget(1);
    spans.forget(2);
    assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
}

/// Memory the runtime maps, unmaps or writes names the textures that
/// are there: among packed neighbours the one whose held levels the
/// range lies in (it ends where the next one starts), and the ones
/// that start inside the range.
#[test]
fn memory_changed_under_packed_neighbours_names_the_ones_there() {
    let mut spans = Spans::default();
    let at = 0x7_0000_0000u64;
    assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
    assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
    assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
    // Inside the first one's held levels.
    assert_eq!(spans.slots_in(at + 0x1000, at + 0x2000), [1]);
    // Inside the second's: not the first, which ends where it starts.
    assert_eq!(spans.slots_in(at + 0x3000, at + 0x4000), [2]);
    // Past the last start: the last one.
    assert_eq!(spans.slots_in(at + 0x20000, at + 0x21000), [3]);
    // A range over all of them.
    assert_eq!(spans.slots_in(at, at + 0x8000), [1, 2, 3]);
    // Past the end of all: none.
    assert_eq!(spans.slots_in(at + 0x32000, at + 0x33000), [] as [u32; 0]);
}

/// A write names the textures that hold its bytes: the one that
/// starts where the write starts, not the neighbour before it, whose
/// held levels end there.
#[test]
fn a_write_at_the_start_of_a_packed_texture_names_it_alone() {
    let mut spans = Spans::default();
    let at = 0x7_0000_0000u64;
    assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
    assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
    assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
    // A request that fills the second texture's held levels.
    assert_eq!(spans.slots_in(at + 0x2000, at + 0x6000), [1, 2]);
    assert_eq!(spans.slots_holding(at + 0x2000, at + 0x6000), [2]);
    // From inside the first one's held levels on: both.
    assert_eq!(spans.slots_holding(at + 0x1000, at + 0x3000), [1, 2]);
    // A whole 64 KiB page: every texture that starts in it.
    assert_eq!(spans.slots_holding(at, at + 0x10000), [1, 2, 3]);
    // Past the last start, the last one; past all, or no bytes, none.
    assert_eq!(spans.slots_holding(at + 0x20000, at + 0x21000), [3]);
    assert_eq!(spans.slots_holding(at + 0x32000, at + 0x33000), [] as [u32; 0]);
    assert_eq!(spans.slots_holding(at + 0x2000, at + 0x2000), [] as [u32; 0]);
}

/// A write behind the guards' back under a placed texture: a slot
/// waiting for its first upload is left alone, one uploaded before is
/// counted, and made due two frames on when that is asked for. (The
/// ranges are handed over here, not through the list all heaps share.)
#[test]
fn a_page_write_makes_an_uploaded_texture_slot_due_when_asked() {
    let Some(heap) = HostHeap::new(false, 8) else {
        return; // no host GPU
    };
    let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
    // 64x64 BC7, one mip, at an address no test and no title uses.
    let at = 0x7fed_0000_0000u64;
    let mut desc = [0u32; 16];
    (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
    let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
    assert!(heap.note_buffer(1, Some(&view), false).is_empty());
    let written = [(at, at + 0x1000)];
    // Waiting for its first upload: held, not uploaded, nothing done.
    assert_eq!(heap.slots_written_under(&written, 50, true), [1, 0, 0]);
    let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
    assert_eq!(queued, 1);
    heap.texture_slot_done(1, write, None);
    assert_eq!(slots(u64::MAX), []);
    // Uploaded and out of the queue. Memory elsewhere: nothing.
    assert_eq!(heap.slots_written_under(&[(at + 0x10_0000, at + 0x10_1000)], 60, true), [0, 0, 0]);
    // Under it, counted only: it stays out of the queue.
    assert_eq!(heap.slots_written_under(&written, 60, false), [1, 1, 0]);
    assert_eq!(slots(u64::MAX), []);
    // Under it, asked for: due two frames on, not before.
    assert_eq!(heap.slots_written_under(&written, 60, true), [1, 1, 1]);
    assert_eq!(slots(61), []);
    assert_eq!(slots(62), [1]);
}

/// `VICTORY_STALE_TEXTURES=0`: nothing is ever stale, and a view that
/// overlaps others is left out of the spans, as before.
#[test]
fn never_stale_leaves_overlapping_views_out() {
    let mut spans = Spans { rule: Rule::Never, ..Default::default() };
    assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
    assert!(spans.note(2, 0x2000, 0x4000, true).is_empty());
    assert!(spans.note(3, 0x1000, 0x2000, true).is_empty());
    assert_eq!(spans.slots_in(0, u64::MAX), [1]);
}

/// The rule until run 188 (`VICTORY_STALE_TEXTURES=overlap`): a view
/// written over memory that older views describe otherwise makes
/// those stale; views of the same span are one texture's.
#[test]
fn a_newer_view_of_other_memory_makes_the_older_stale() {
    let mut spans = Spans { rule: Rule::Overlap, ..Default::default() };
    // Three textures side by side, the first in two slots.
    assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
    assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
    assert!(spans.note(3, 0x3000, 0x4000, true).is_empty());
    assert!(spans.note(4, 0x8000, 0x9000, true).is_empty());
    // The same slot written with the same span again: nothing changes.
    assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
    assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
    assert_eq!(spans.slots_in(0x4000, 0x8000), [] as [u32; 0]);
    // A draw makes a slot whose view overlaps them: left out, nothing stale.
    assert!(spans.note(9, 0x2000, 0x3800, false).is_empty());
    assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
    // The title writes a texture over the end of the first and all of
    // the second: their three slots are stale.
    let mut stale = spans.note(5, 0x2000, 0x4000, true);
    stale.sort_unstable();
    assert_eq!(stale, [1, 2, 3]);
    assert_eq!(spans.slots_in(0, u64::MAX), [5, 4]);
    // Another start in the same memory: stale in turn. Another length
    // from the same start too.
    assert_eq!(spans.note(6, 0x2800, 0x3000, true), [5]);
    assert_eq!(spans.note(7, 0x2800, 0x2c00, true), [6]);
    // A slot that moves to another texture leaves its span behind.
    assert!(spans.note(7, 0x8000, 0x9000, true).is_empty());
    assert_eq!(spans.slots_in(0x2800, 0x2c00), [] as [u32; 0]);
    assert_eq!(spans.slots_in(0x8000, 0x8001), [4, 7]);
    spans.forget(4);
    spans.forget(7);
    assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
}

/// Memory the runtime maps under a slot's texture makes the slot due
/// again from the next frame; a stale slot leaves the queue.
#[test]
fn remapped_memory_makes_its_texture_slots_due() {
    let Some(heap) = HostHeap::new(false, 8) else {
        return; // no host GPU
    };
    let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
    // 64x64 BC7, one mip, at an address no test and no title uses.
    let at = 0x7fee_0000_0000u64;
    let view = |address: u64, width: u32| {
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
    };
    let len = crate::resource::placed_bytes(&[3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0]).unwrap();
    assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
    let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
    assert_eq!(queued, 1);
    heap.texture_slot_done(1, write, None);
    assert_eq!(slots(u64::MAX), []);
    // Memory elsewhere: nothing. Under the texture: due from the next frame.
    remapped((at + 2 * len) as usize, 0x1000);
    remapped(at as usize, 0x1000);
    assert_eq!(heap.texture_slots_remapped(50), 1);
    assert_eq!(slots(50), []);
    assert_eq!(slots(51), [1]);
    // A wider texture written at the same address: slot 1 is stale.
    assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [(1, 0)]);
    assert_eq!(slots(u64::MAX), [2]);
}

/// A write of no placed texture view forgets the slot in the spans
/// whether it goes by their lock or not (`spans_quick`): slots that are
/// in them stay marked, also one another's view made stale.
#[test]
fn writes_of_other_views_leave_the_spans_as_under_their_lock() {
    let Some(heap) = HostHeap::new(false, 8) else {
        return; // no host GPU
    };
    let marked = |slot: u32| heap.spanned.all(u64::MAX).contains(&slot);
    let at = 0x7fed_0000_0000u64;
    let view = |address: u64, width: u32| {
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
    };
    assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
    assert!(marked(1) && !marked(2));
    // Slot 1 made stale by slot 2: out of `by_slot`, still in `first`.
    assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [(1, 0)]);
    assert!(marked(1) && marked(2));
    assert!(heap.placed.lock().unwrap().first.contains_key(&1));
    // Written with no view: forgotten, under the lock, and unmarked.
    assert!(heap.note_buffer(1, None, false).is_empty());
    assert!(!marked(1) && !heap.placed.lock().unwrap().first.contains_key(&1));
    // A slot never in the spans: nothing there to change.
    assert!(heap.note_buffer(3, None, false).is_empty());
    assert!(heap.note_buffer(2, None, false).is_empty());
    let spans = heap.placed.lock().unwrap();
    assert!(spans.by_slot.is_empty() && spans.by_start.is_empty() && spans.first.is_empty());
    assert!(heap.spanned.all(u64::MAX).is_empty());
}

#[test]
fn a_set_of_slots_holds_what_was_put_in() {
    let set = Slots::new(200);
    for slot in [199, 0, 64, 63, 130, 64] {
        set.put(slot);
    }
    assert_eq!(set.all(u64::MAX), [0, 63, 64, 130, 199]);
    assert_eq!(set.part::<2>(0), [0, 64, 130]);
    assert!(set.remove(64) && !set.remove(64) && !set.remove(5));
    assert_eq!(set.take(), [0, 63, 130, 199]);
    assert!(set.take().is_empty());
}

#[test]
fn spread_scan_visits_each_live_slot_in_its_original_part() {
    let set = Slots::new(201);
    let live: Vec<u32> = (0..201).filter(|slot| slot % 5 != 2).collect();
    for &slot in &live {
        set.put(slot);
    }
    for part in 0..16 {
        let expected: Vec<_> = live.iter().copied().filter(|slot| slot % 16 == part).collect();
        assert_eq!(set.part::<16>(part), expected);
    }
    assert!(set.part::<16>(16).is_empty());
    assert_eq!(set.take(), live);
}

/// A slot a draw read through a table leaves the queue; the title's
/// next write of it waits for its draw, and is due after the grace
/// frames if none reads it.
#[test]
fn slots_read_through_tables_leave_the_texture_queue() {
    let Some(heap) = HostHeap::new(false, 8) else {
        return; // no host GPU
    };
    let frame = 100;
    let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
    let texture = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
    assert!(is_texture_view(&texture));
    heap.queue_texture(2, true, false, frame);
    heap.queue_texture(3, true, false, frame);
    assert_eq!(slots(frame), [3, 2]);
    heap.tabled_in(3, true, frame);
    assert_eq!(slots(frame), [2]);
    // Made in place by the draw that read it: still out.
    heap.queue_texture(3, true, true, frame);
    assert_eq!(slots(frame), [2]);
    // Written again in the next frame: due once the grace frames have
    // passed without a draw that reads it.
    heap.queue_texture(3, true, false, frame + 1);
    assert_eq!(slots(frame + TABLED_GRACE), [2]);
    assert_eq!(slots(frame + 1 + TABLED_GRACE), [3, 2]);
    // The draw comes after all: out again.
    heap.tabled_in(3, true, frame + 1);
    assert_eq!(slots(u64::MAX), [2]);
    // A slot of a table no draw read stays queued; its next write waits.
    heap.tabled_in(2, false, frame + 1);
    assert_eq!(slots(frame + 1), [2]);
    heap.queue_texture(2, true, false, frame + 2);
    assert_eq!(slots(frame + 2), []);
    // Long after the last table, a write is due at once.
    heap.queue_texture(2, true, false, frame + 3 + TABLED_FRAMES);
    assert_eq!(slots(frame + 3 + TABLED_FRAMES), [2]);
}

#[test]
fn dynamic_slots_are_held_until_released() {
    let Some(heap) = HostHeap::new(false, 4) else {
        return; // no host GPU
    };
    let a = heap.dynamic(heap.dynamic - 100).unwrap();
    let b = heap.dynamic(60).unwrap();
    assert_eq!((a, b), (4, 4 + heap.dynamic - 100));
    // 40 left at the end: 50 do not fit until something is given back.
    assert_eq!(heap.dynamic(50), None);
    heap.release(a, 50);
    assert_eq!(heap.dynamic(50), Some(4));
    assert_eq!(heap.dynamic(40), Some(4 + heap.dynamic - 40));
}

#[test]
fn a_lane_takes_slots_from_its_chunk_and_gives_the_chunk_back_whole() {
    let Some(heap) = HostHeap::new(false, 4) else {
        return; // no host GPU
    };
    let free = |h: &HostHeap| h.free.load(std::sync::atomic::Ordering::Relaxed);
    let all = free(&heap);
    // Two ranges side by side in one chunk, taken whole.
    let a = heap.dynamic_chunked(1, 10).unwrap();
    let b = heap.dynamic_chunked(1, 20).unwrap();
    assert_eq!(b, a + 10);
    assert_eq!(free(&heap), all - CHUNK);
    // Another lane takes another chunk.
    let c = heap.dynamic_chunked(2, 5).unwrap();
    assert!(c.abs_diff(a) >= CHUNK);
    // A range that does not fit moves the lane on; the old chunk comes
    // back once its ranges do.
    let d = heap.dynamic_chunked(1, CHUNK - 10).unwrap();
    assert!(d.abs_diff(a) >= CHUNK);
    heap.release(a, 10);
    assert_eq!(free(&heap), all - 3 * CHUNK);
    heap.release(b, 20);
    assert_eq!(free(&heap), all - 2 * CHUNK);
    // Its slots are anyone's again.
    heap.release(c, 5);
    heap.release(d, CHUNK - 10);
    assert_eq!(free(&heap), all - 2 * CHUNK, "the lanes still take from theirs");
}

#[test]
fn dynamic_search_can_find_a_run_across_the_cursor() {
    let Some(heap) = HostHeap::new(false, 4) else {
        eprintln!("no host descriptor heap; skipped");
        return;
    };
    let first = heap.dynamic(1).unwrap();
    let left = heap.dynamic(2).unwrap();
    let right = heap.dynamic(2).unwrap();
    let rest = heap.dynamic(heap.dynamic - 5).unwrap();
    assert_eq!((first, left, right, rest), (4, 5, 7, 9));

    // Reallocating the left half puts the cursor back in the middle.
    heap.release(left, 2);
    assert_eq!(heap.dynamic(2), Some(left));
    heap.release(left, 2);
    heap.release(right, 2);
    assert_eq!(heap.dynamic(4), Some(left));
    assert_eq!(heap.dynamic(1), None);

    // A free slot at each physical end does not form a two-slot range.
    heap.release(first, 1);
    let last = first + heap.dynamic - 1;
    heap.release(last, 1);
    assert_eq!(heap.dynamic(2), None);
}

/// Descriptors of three raw views as [`raw_layout_of`] is given them.
fn raw_three(make: impl Fn(u64, u32) -> Vec<u8>, start: u64, bytes: u32) -> [Vec<u8>; 3] {
    [make(start, bytes), make(start + 16, bytes), make(start, bytes - 16)]
}

#[test]
fn raw_layouts_are_found_or_left_alone() {
    let (start, bytes) = (0x12_3456_7840u64, 1024u32);
    // The one `move_raw` knows: the address, the bytes, flags.
    let known = |address: u64, bytes: u32| {
        let mut d = vec![0u8; 32];
        d[..8].copy_from_slice(&address.to_le_bytes());
        d[8..12].copy_from_slice(&bytes.to_le_bytes());
        d[12..16].copy_from_slice(&0x3000_7fac_u32.to_le_bytes());
        d
    };
    let [a, b, c] = raw_three(known, start, bytes);
    assert_eq!(raw_layout_of(&a, &b, &c, start, bytes), Some(RawLayout { len: 32, through: None, address: 0, size: 8, unit: 1 }));
    // A stride above the address's 48 bits, the length in dwords, further on.
    let other = |address: u64, bytes: u32| {
        let mut d = vec![0u8; 64];
        d[4..8].copy_from_slice(&0xdead_beef_u32.to_le_bytes());
        d[16..24].copy_from_slice(&(address | 4 << 48).to_le_bytes());
        d[28..32].copy_from_slice(&(bytes / 4).to_le_bytes());
        d
    };
    let [a, b, c] = raw_three(other, start, bytes);
    assert_eq!(raw_layout_of(&a, &b, &c, start, bytes), Some(RawLayout { len: 64, through: None, address: 16, size: 28, unit: 4 }));
    // Its end as well as its length: not understood.
    let ended = |address: u64, bytes: u32| {
        let mut d = known(address, bytes);
        d[16..24].copy_from_slice(&(address + u64::from(bytes)).to_le_bytes());
        d
    };
    let [a, b, c] = raw_three(ended, start, bytes);
    assert_eq!(raw_layout_of(&a, &b, &c, start, bytes), None);
    // No address at all (an index into something of the driver's).
    let index = |address: u64, bytes: u32| {
        let mut d = vec![0u8; 32];
        d[..4].copy_from_slice(&((address >> 4) as u32 ^ bytes).to_le_bytes());
        d
    };
    let [a, b, c] = raw_three(index, start, bytes);
    assert_eq!(raw_layout_of(&a, &b, &c, start, bytes), None);
    // The address twice.
    let twice = |address: u64, bytes: u32| {
        let mut d = known(address, bytes);
        d[16..24].copy_from_slice(&address.to_le_bytes());
        d
    };
    let [a, b, c] = raw_three(twice, start, bytes);
    assert_eq!(raw_layout_of(&a, &b, &c, start, bytes), None);
}

#[test]
fn claim_free_runs_skips_taken_and_coalesces() {
    let mut taken = vec![false; 140];
    taken[0..60].fill(true);
    taken[70..80].fill(true);
    let (runs, claimed) = claim_free_runs_in(&mut taken, 0, 140, |i| (58..72).contains(&i) || i == 100);
    assert_eq!(claimed, 11);
    assert_eq!(runs, vec![(60, 10), (100, 1)]);
    for i in 60..70 {
        assert!(taken[i]);
    }
    assert!(taken[100]);
    for (first, len) in runs {
        taken[first..first + len].fill(false);
    }
    assert!(taken[59]);
    assert!(!taken[60]);
    assert!(taken[70]);
    assert!(!taken[100]);
}

#[test]
fn unpin_free_dynamic_slots_clears_released_and_preserves_live() {
    use std::sync::atomic::Ordering;
    let Some(host) = host() else { return };
    let Some(heap) = HostHeap::new(false, 64) else { return };
    let Some((buf, _)) = host.shared_buffer(4096) else { return };
    let Some((live_buf, _)) = host.shared_buffer(4096) else { return };
    // SAFETY: live D3D12 buffers.
    let gpu = unsafe { buf.GetGPUVirtualAddress() };

    let base = heap.dynamic(3).expect("allocate 3 dynamic slots");
    let live_slot = heap.dynamic(1).expect("allocate 1 live dynamic slot");
    assert!(base >= heap.count);
    let (s0, s1, s2) = (base, base + 1, base + 2);

    heap.raw_at(s0, &buf, 0, 4096);
    heap.raw_uav_at(s1, &buf, 0, 4096);
    heap.constant_at(s2, &buf, gpu, 256, None);
    heap.raw_at(live_slot, &live_buf, 0, 4096);

    // Before release, all 4 dynamic slots are taken so sweep must touch 0.
    assert_eq!(heap.unpin_free_dynamic_slots(), 0);
    assert!(!heap.kept[s0 as usize].load(Ordering::Acquire).is_null());
    assert!(!heap.kept[live_slot as usize].load(Ordering::Acquire).is_null());

    // Release only [base..base+3); keep `live_slot` allocated.
    heap.release(base, 3);
    let free_before = heap.free.load(Ordering::Relaxed);
    assert_eq!(heap.unpin_free_dynamic_slots(), 3);
    assert_eq!(heap.free.load(Ordering::Relaxed), free_before);

    // Released slots are nulled and unpinned; live slot stays untouched.
    assert!(heap.kept[s0 as usize].load(Ordering::Acquire).is_null());
    assert!(heap.kept[s1 as usize].load(Ordering::Acquire).is_null());
    assert!(heap.kept[s2 as usize].load(Ordering::Acquire).is_null());
    assert!(!heap.kept[live_slot as usize].load(Ordering::Acquire).is_null());

    // Second sweep is an idempotent no-op.
    assert_eq!(heap.unpin_free_dynamic_slots(), 0);

    // Drain retire queue so references drop cleanly when no GPU work is in flight.
    crate::host::drain_retired_for_test();
    assert_eq!(crate::host::references(&buf), 1);
    assert!(crate::host::references(&live_buf) >= 2);

    // Exercise multi-chunk (> 256) batched nulling and COM pointer dedup.
    const WIDE: u32 = 300;
    if let Some(wide_base) = heap.dynamic(WIDE) {
        for off in 0..WIDE {
            heap.constant_at(wide_base + off, &buf, gpu, 256, None);
        }
        assert!(crate::host::references(&buf) > WIDE);
        heap.release(wide_base, WIDE);
        assert_eq!(heap.unpin_free_dynamic_slots(), WIDE as usize);
        for off in 0..WIDE {
            let idx = (wide_base + off) as usize;
            assert!(heap.kept[idx].load(Ordering::Acquire).is_null());
        }
        crate::host::drain_retired_for_test();
        assert_eq!(crate::host::references(&buf), 1);
    }
    heap.release(live_slot, 1);
    assert_eq!(heap.unpin_free_dynamic_slots(), 1);
    crate::host::drain_retired_for_test();
    assert_eq!(crate::host::references(&live_buf), 1);
    // SAFETY: plain device query.
    assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
}
