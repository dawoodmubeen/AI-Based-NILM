"""Read-only Google APIs, chunk checkpoints, and atomic CSV publication."""
import csv
import json
import random
import re
import time
from pathlib import Path
from .config import data_dir, write_json

FOLDER_ID = '1V-o7I8CMwzdlt5wXJgH1Evm4jRRf5lcx'


def request(call, attempts=8):
    for attempt in range(attempts):
        try:
            return call.execute()
        except Exception as exc:
            code = getattr(getattr(exc, 'resp', None), 'status', None)
            if code not in (429, 500, 502, 503, 504) or attempt == attempts-1:
                raise
            time.sleep(min(60, 2**attempt) + random.random())


def column_letter(n):
    result = ''
    while n:
        n, remainder = divmod(n-1, 26)
        result = chr(65+remainder) + result
    return result


def acquire(drive_api, sheets_api, worksheet_choices=None, chunk_rows=5000):
    """Explicitly choose a tab if multiple nonempty worksheets exist."""
    worksheet_choices = worksheet_choices or {}
    found, token = {}, None
    while True:
        response = request(drive_api.files().list(
            q=f"'{FOLDER_ID}' in parents and trashed=false and mimeType='application/vnd.google-apps.spreadsheet'",
            fields='nextPageToken,files(id,name,modifiedTime)', pageSize=100, pageToken=token))
        for item in response.get('files', []):
            match = re.fullmatch(r'House\s*(\d+)', item['name'], re.I)
            if match and 1 <= int(match[1]) <= 42:
                house = f'House{int(match[1])}'
                if house in found:
                    raise ValueError(f'Duplicate spreadsheet for {house}')
                found[house] = item
        token = response.get('nextPageToken')
        if not token:
            break
    if set(found) != {f'House{i}' for i in range(1, 43)}:
        raise ValueError(f'Expected 42 sheets; discovered {len(found)}')
    dest = data_dir()
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = dest / 'acquisition_manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for house, item in sorted(found.items(), key=lambda pair: int(pair[0][5:])):
        meta = request(sheets_api.spreadsheets().get(spreadsheetId=item['id'], fields='sheets.properties'))
        tabs = [s['properties'] for s in meta['sheets'] if s['properties'].get('gridProperties', {}).get('rowCount', 0)]
        selected = worksheet_choices.get(house)
        if len(tabs) != 1 and selected is None:
            raise ValueError(f'{house} has multiple tabs: {[t["title"] for t in tabs]}. Set WORKSHEET_CHOICES.')
        tab = next((t for t in tabs if t['title'] == selected), None) if selected else tabs[0]
        if tab is None:
            raise ValueError(f'{house}: unknown worksheet {selected}')
        signature = [item['id'], item['modifiedTime'], tab['title'], chunk_rows]
        final = dest / f'{house}.csv'
        state = manifest.get(house, {})
        if state.get('signature') == signature and state.get('complete') and final.exists():
            print(f'{house}: verified source unchanged, skipping')
            continue
        stage = dest / f'.{house}_chunks'
        stage.mkdir(exist_ok=True)
        if state.get('signature') != signature:
            state = {'signature': signature, 'chunks': [], 'complete': False}
        rows, cols = tab['gridProperties']['rowCount'], tab['gridProperties']['columnCount']
        # Chunk files replace atomically; interrupted writes are never appended twice.
        for start in range(1, rows+1, chunk_rows):
            part = stage / f'{start}.json'
            if start in state['chunks'] and part.exists():
                continue
            title = tab['title'].replace("'", "''")
            values = request(sheets_api.spreadsheets().values().get(
                spreadsheetId=item['id'], range=f"'{title}'!A{start}:{column_letter(cols)}{min(rows,start+chunk_rows-1)}",
                valueRenderOption='UNFORMATTED_VALUE', dateTimeRenderOption='SERIAL_NUMBER')).get('values', [])
            # Sheets omits trailing blank rows from values; preserve their positions.
            expected_rows=min(chunk_rows,rows-start+1)
            values += [[] for _ in range(expected_rows-len(values))]
            write_json(part, values)
            state['chunks'].append(start)
            manifest[house] = state
            write_json(manifest_path, manifest)
            print(f'{house}: rows {start}-{min(rows,start+chunk_rows-1)}')
        first = json.loads((stage / '1.json').read_text())
        if not first or not first[0]:
            raise ValueError(f'{house}: empty header')
        header = first[0]
        if len(set(header)) != len(header) or '' in header:
            raise ValueError(f'{house}: duplicate or empty headers require review')
        temporary = final.with_suffix('.csv.tmp')
        count = 0
        with temporary.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            for start in range(1, rows+1, chunk_rows):
                values = json.loads((stage / f'{start}.json').read_text())
                for row in values[1:] if start == 1 else values:
                    if len(row) > len(header):
                        raise ValueError(f'{house}: row wider than header')
                    writer.writerow(row + ['']*(len(header)-len(row)))
                    count += 1
        # Recheck source version: avoid publishing a mixture of spreadsheet revisions.
        latest = request(drive_api.files().get(fileId=item['id'], fields='modifiedTime'))
        if latest['modifiedTime'] != item['modifiedTime']:
            raise RuntimeError(f'{house} changed during acquisition; rerun to restart it')
        temporary.replace(final)
        state.update(complete=True, data_rows=count, header=header)
        write_json(manifest_path, manifest)
    return manifest
