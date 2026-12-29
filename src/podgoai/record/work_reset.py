"""Resolve uncertain WIP reset writes by readback, never by replaying a write."""
from podgoai.tone.common import ControlError, parse_slot, parse_setlist

def verified_reset(pedal, path, setlist, slot, listed):
    from podgoai.record.output_job import native_id, blank_template
    target = parse_slot(slot)
    target_setlist = parse_setlist(setlist, pedal.device.list_setlists() or ["Factory", "User"])
    # Read-only navigation is needed to establish stored content, even if the
    # caller already happens to be in the WIP. Choose no write destination here.
    away = next((p['slot'] for p in listed.get('presets',[]) if p['slot'] != target), None)
    if away is None:
        raise ControlError('no alternate slot available for stored reset verification')
    recovered = False
    try:
        result = pedal.import_pgp(path, setlist, slot)
        if not result.get('ok'):
            raise ControlError(result.get('error','reset import failed'))
    except Exception as error:
        # An ACK timeout may have applied the full default buffer. Only a full
        # native comparison for this product/firmware permits the scoped save.
        outcome = getattr(pedal.device, 'last_write_outcome', None) or {}
        state = pedal.status()
        if state.get('slot') != target or state.get('setlist') != target_setlist:
            raise error
        current = pedal.device.active_preset()
        if native_id(current, True) != blank_template(current)[1]:
            raise error
        if outcome.get('operation') == 'save_preset':
            result = {'save_acknowledged': False}
        else:
            result = pedal.save_preset(name='New Preset', setlist=setlist, slot=slot)
            if not result.get('saved'):
                raise ControlError('default buffer verified but saving not acknowledged')
        recovered = True
    # Normal imports also require full native verification, not only model IDs.
    current = pedal.device.active_preset()
    expected = blank_template(current)[1]
    if native_id(current, True) != expected:
        raise ControlError('reset buffer differs from full default template')
    pedal.recall(setlist, away)
    stored = pedal.recall(setlist, slot)
    current = pedal.device.active_preset()
    if stored.get('name') != 'New Preset' or native_id(current, True) != expected:
        raise ControlError('stored WIP reset readback differs from default template')
    return {**result, 'ok':True, 'saved':True, 'storage_verified':True,
            'readback_verified':True, 'recovered_uncertain_write':recovered,
            'slot_label':stored.get('slot_label'), 'name':'New Preset'}
