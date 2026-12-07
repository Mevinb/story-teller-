import json
import logging
import threading

import pytest

import activity


@pytest.fixture(autouse=True)
def isolated_activity(tmp_path, monkeypatch):
    monkeypatch.setenv('STORY_ACTIVITY_DB', str(tmp_path / 'activity.sqlite3'))


def test_persistent_history_pagination_filters_and_literal_search():
    for index in range(9):
        activity.record(f'Panel {index} 100%', source='render', project='atlas', level='warning' if index == 5 else 'info')
    activity.record('A different project', source='models', project='other', level='error')
    first = activity.query(limit=3, project='atlas')
    second = activity.query(limit=3, project='atlas', before=first['next_before'])
    assert len(first['events']) == len(second['events']) == 3
    assert first['events'][-1]['id'] > second['events'][0]['id']
    assert first['has_more'] and first['counts']['error'] == 1
    assert len(activity.query(search='100%')['events']) == 9
    assert len(activity.query(level='warning')['events']) == 1
    activity._READY.clear()
    assert len(activity.query()['events']) == 10


def test_background_operation_carries_context_and_traceback_without_secrets(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setenv('SAMPLE_API_KEY', 'private-secret-value')
    handler = activity.ActivityHandler()
    logger = logging.getLogger('test.activity')
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

    def work():
        logger.info('Using private-secret-value')
        activity.progress('Loading model', details={'api_key': 'a key with spaces', 'model': 'Qwen'})
        entered.set()
        assert release.wait(5)

    try:
        worker = threading.Thread(target=activity.task(work, source='page-prompts', project='atlas', title='Page prompts'))
        worker.start()
        assert entered.wait(5)
        data = activity.query()
        assert data['active'][0]['message'] == 'Loading model'
        assert data['active'][0]['details']['api_key'] == '[redacted]'
        assert all(event['project'] == 'atlas' for event in data['events'])
        assert 'private-secret-value' not in json.dumps(data)
        release.set()
        worker.join(5)
        assert not activity.query()['active']
    finally:
        release.set()
        logger.removeHandler(handler)

    def broken():
        raise RuntimeError('Provider connection lost')
    with pytest.raises(RuntimeError):
        activity.task(broken, source='models', project='atlas', title='Load model')()
    error = activity.query(level='error')['events'][0]
    assert 'Provider connection lost' in error['details']['traceback']


def test_activity_storage_failure_does_not_stop_work(tmp_path, monkeypatch):
    parent = tmp_path / 'not-a-folder'
    parent.write_text('file')
    monkeypatch.setenv('STORY_ACTIVITY_DB', str(parent / 'activity.db'))
    called = []
    activity.task(lambda: (called.append(True), activity.progress('Still working')), source='system', project='', title='Task')()
    assert called == [True]


def test_process_logs_append_once_and_survive_rotation(tmp_path):
    path = tmp_path / 'comfyui.log'
    path.write_text('Queued panel\nERROR: GPU failed\npartial')
    activity.ingest_process_logs(tmp_path)
    activity.ingest_process_logs(tmp_path)
    data = activity.query()
    assert len(data['events']) == 2 and data['counts']['error'] == 1
    with path.open('a') as handle:
        handle.write(' line\n')
    activity.ingest_process_logs(tmp_path)
    assert activity.query()['events'][0]['message'] == 'partial line'
    path.rename(tmp_path / 'comfyui.log.old')
    path.write_text('New process\n')
    activity.ingest_process_logs(tmp_path)
    assert activity.query()['events'][0]['message'] == 'New process'


def test_interrupted_workers_leave_a_durable_warning():
    with activity.database() as db:
        db.execute("INSERT INTO operations VALUES('dead',99999999,'generation','atlas','Generate chapter','running','Working',1,1,'{}')")
    assert activity.query()['active'] == []
    assert activity.query(level='warning')['events'][0]['operation'] == 'dead'
    assert len(activity.query(level='warning')['events']) == 1


def test_api_records_requests_redacts_diagnostics_and_validates_filters(tmp_path, monkeypatch):
    import app as server
    from web import render_monitor
    monkeypatch.setattr(render_monitor, 'start', lambda: None)
    monkeypatch.setattr(server.sys_logger, 'LOGS_DIR', str(tmp_path))
    client = server.create_app().test_client()
    client.post('/api/activity-probe')
    result = client.get('/api/activity').json
    assert any(event['details'].get('status_code') == 404 for event in result['events'])
    count = len(result['events'])
    assert len(client.get('/api/activity').json['events']) == count
    for query in ('limit=-2', 'limit=9999999', 'before=nope', 'source=missing', 'level=missing'):
        assert client.get('/api/activity?' + query).status_code == 400
    assert client.get('/api/activity/raw?source=../../.env').status_code == 400
    (tmp_path / 'llama_server.log').write_text('Authorization: Bearer secret-token\nGPU loaded\n')
    raw = client.get('/api/activity/raw?source=llama').json
    assert 'secret-token' not in str(raw) and 'GPU loaded' in str(raw)
    exported = client.get('/api/activity/export?source=api&limit=5000')
    assert exported.status_code == 200 and exported.mimetype == 'application/json'
    assert all(event['source'] == 'api' for event in exported.json['events'])


def test_render_monitor_tracks_waiting_and_completion(tmp_path, monkeypatch):
    from web import render_monitor
    directory = tmp_path / 'atlas' / 'chapters'
    directory.mkdir(parents=True)
    path = directory / 'chapter_001.md'
    path.write_text('# Chapter 1\n\nA train arrives.')
    details = {'chapter_path': str(path), 'prompt_id': 'prompt1'}
    activity.external('render:prompt1', project='atlas', title='Page 1', status='queued', message='Queued', details=details)
    monkeypatch.setattr(render_monitor.manga_comfy, 'refresh_jobs', lambda *args: ({'p01': {'prompt_id': 'prompt1', 'status': 'queued'}}, False))
    render_monitor.refresh()
    assert activity.query()['active'][0]['status'] == 'waiting'
    monkeypatch.setattr(render_monitor.manga_comfy, 'refresh_jobs', lambda *args: ({'p01': {'prompt_id': 'prompt1', 'status': 'done'}}, True))
    render_monitor.refresh()
    assert not activity.query()['active']
    assert activity.query()['events'][0]['message'] == 'Page 1: done'
