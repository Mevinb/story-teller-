"""Wardrobe policy is shared by live generation, persisted exports and cache replay."""
import copy
import json

import pytest

from pipeline import story_pages
from test_story_pages import Model, adapted, project, wait_for


def test_reviewed_scope_keeps_prefix_and_ending_outfits_across_room_moves(tmp_path, monkeypatch):
    directory = project(tmp_path)
    baseline = adapted()
    model = Model(baseline)
    story_pages.start(directory, lambda: model)
    old = wait_for(directory)
    protected = (tmp_path / 'story_pages/pages/page_0001.txt').read_bytes()

    # Inject the plan boundary independently of its JSON parser. The final
    # source scene has an authorized layer change in its last panel.
    def apply(root, result, chapter, scene, text, start_number, previous_page=None):
        if start_number < 2:
            return copy.deepcopy(result), [None] * len(result['pages'])
        updated = copy.deepcopy(result)
        updated['wardrobe']['Maya'] = 'olive coat over a cream shirt; black trousers'
        for page in updated['pages']:
            for panel in page['panels']:
                for actor in panel['characters']:
                    actor.update(outfit='olive coat over a cream shirt; black trousers', coverage='')
        rule = {'episode': 'station-visit', 'outfits': dict(updated['wardrobe']), 'carry_previous': True}
        if chapter == 1:
            rule['changes'] = [{'name': 'Maya', 'panel': 1, 'outfit': 'cream shirt; black trousers',
                                'verified': True, 'source': 'Source says she takes off her coat.'}]
        return updated, [copy.deepcopy(rule) for _ in updated['pages']]

    monkeypatch.setattr(story_pages.story_page_wardrobe, 'apply_scene', apply)
    updated = story_pages.payload(directory)
    assert updated['pages'][0]['prompt'] == old['pages'][0]['prompt']
    assert (tmp_path / 'story_pages/pages/page_0001.txt').read_bytes() == protected
    for page in updated['pages'][1:]:
        actor = page['context']['panels'][0]['characters'][0]
        assert actor['outfit'] == 'cream shirt; black trousers'
        assert actor['wardrobe_locked']
        assert 'grey raincoat' not in page['prompt']
    # Replaying cached scenes must use the same wardrobe state as the UI,
    # without creating another model request or discarding the prefix.
    story_pages.start(directory, lambda: pytest.fail('All source scenes are already cached.'))
    resumed = wait_for(directory)
    assert resumed['status'] == 'ready'
    assert [p['prompt'] for p in resumed['pages']] == [p['prompt'] for p in updated['pages']]
    saved = json.loads((tmp_path / 'story_pages/page_prompts.json').read_text())
    assert saved['pages'][2]['context'] == resumed['pages'][2]['context']
    assert (tmp_path / 'story_pages/pages/page_0001.txt').read_bytes() == protected


def test_cleared_locked_outfit_does_not_fall_back_to_scene_clothes():
    page = copy.deepcopy(adapted()['pages'][0])
    page['wardrobe'] = {'Maya': 'red dress'}
    page['panels'][0]['characters'][0]['outfit'] = 'red dress'
    context = story_pages.build_page_context(page, wardrobe_policy={
        'episode': 'clear', 'outfits': {'Maya': ''}, 'carry_previous': False,
    })
    rendered = story_pages._prompt(page, {}, story_pages.DEFAULTS,
        story_pages.manga_render.layout(page['panels'], 'rtl'), context)
    assert 'red dress' not in rendered
