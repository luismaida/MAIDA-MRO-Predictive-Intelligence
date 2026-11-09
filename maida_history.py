"""Local snapshots for MAIDA. No network or model execution."""
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import uuid


def _connect(root):
    folder = Path(root) / 'local_state'
    folder.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(folder / 'scenario_history.sqlite3', timeout=10)
    connection.execute(
        'CREATE TABLE IF NOT EXISTS scenarios ('
        'id TEXT PRIMARY KEY, name TEXT NOT NULL, created_utc TEXT NOT NULL, '
        'payload TEXT NOT NULL)'
    )
    return connection


def save_snapshot(root, name, snapshot):
    name = name.strip()
    if not name or len(name) > 100:
        raise ValueError('Enter a scenario name of 1 to 100 characters.')
    payload = dict(snapshot)
    payload['schema_version'] = 1
    payload['saved_name'] = name
    payload['created_utc'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    payload['file_sha256'] = {}
    for filename in ('app.py', 'maida_history.py', '.streamlit/config.toml',
                     'model.joblib', 'ata_model.joblib', 'checks.csv', 'ata_findings.csv'):
        path = Path(root) / filename
        if path.is_file():
            payload['file_sha256'][filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    identifier = uuid.uuid4().hex
    with closing(_connect(root)) as connection, connection:
        connection.execute(
            'INSERT INTO scenarios (id, name, created_utc, payload) VALUES (?, ?, ?, ?)',
            (identifier, name, payload['created_utc'], encoded),
        )
    return identifier


def list_snapshots(root):
    with closing(_connect(root)) as connection:
        return connection.execute(
            'SELECT id, name, created_utc FROM scenarios ORDER BY created_utc DESC, rowid DESC'
        ).fetchall()


def load_snapshot(root, identifier):
    with closing(_connect(root)) as connection:
        row = connection.execute(
            'SELECT payload FROM scenarios WHERE id = ?', (identifier,)
        ).fetchone()
    if row is None:
        raise ValueError('The selected scenario was not found.')
    payload = json.loads(row[0])
    if payload.get('schema_version') != 1:
        raise ValueError('Unsupported scenario version.')
    return payload


def show_history(root, snapshot):
    import streamlit as st
    import pandas as pd

    st.subheader('Saved scenarios')
    st.caption('Saved on this computer. Open a saved snapshot or use it as the comparison baseline. The current aircraft inputs and controls remain as entered.')
    name = st.text_input('Scenario name', max_chars=100, key='history_scenario_name')
    try:
        if st.button('SAVE SCENARIO ON THIS COMPUTER', key='history_save'):
            save_snapshot(root, name, snapshot)
            st.success('Scenario saved. It remains available after restarting MAIDA.')

        entries = list_snapshots(root)
        if not entries:
            st.info('No saved scenarios yet. Enter a name and save the current scenario.')
            return
        labels = {entry[0]: entry[1] + ' | ' + entry[2] + ' | ' + entry[0][:6] for entry in entries}
        selected = st.selectbox(
            'Saved scenario', list(labels), format_func=labels.get, key='history_selected'
        )
        saved = load_snapshot(root, selected)
        st.caption('Saved aircraft: ' + str(saved['context']['aircraft']['aircraft_model']))
        st.dataframe(pd.DataFrame([
            {'Metric': key, 'Saved value': 'N/A' if value is None else str(value)}
            for key, value in saved['metrics'].items()
        ]), hide_index=True, use_container_width=True)

        if st.button('USE SAVED SCENARIO AS BASELINE', key='history_use_baseline'):
            st.session_state['maida_comparison_baseline'] = {
                'metrics': saved['metrics'], 'context': saved['context']
            }
            st.session_state['history_baseline_notice'] = saved['saved_name']
            st.rerun()
        notice = st.session_state.get('history_baseline_notice')
        if notice:
            st.caption('Last baseline loaded from history: ' + notice)
        with st.expander('Saved inputs, results and model fingerprints'):
            st.json(saved)
        st.download_button(
            'DOWNLOAD SAVED SCENARIO JSON',
            json.dumps(saved, indent=2, ensure_ascii=False, allow_nan=False).encode('utf-8'),
            'maida_scenario_' + selected[:8] + '.json', 'application/json',
            key='history_download',
        )
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError) as error:
        st.error('Scenario history could not be updated: ' + str(error))
