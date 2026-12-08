"""Portable Excel inspection reports with literal text and inspectable evidence."""
from collections import Counter
import json
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


def write_excel(result, path):
    wb = Workbook()
    wb.remove(wb.active)

    def sheet(title, headers, rows):
        ws = wb.create_sheet(title)
        ws.append(headers)
        for row in rows:
            ws.append(row)
        for row in ws:
            for cell in row:
                if isinstance(cell.value, str):
                    # User-supplied part names must never become Excel formulas.
                    cell.data_type = 's'
                cell.alignment = Alignment(vertical='top', wrap_text=True)
                if isinstance(cell.value, float):
                    cell.number_format = '0.000'
        for cell in ws[1]:
            cell.font = Font(bold=True, color='FFFFFF')
            cell.fill = PatternFill('solid', fgColor='254766')
        ws.freeze_panes = 'A2'
        for row in range(2, ws.max_row+1):
            ws.row_dimensions[row].height = 60 if title in ('All Parts', 'Review Required') else 32
        ws.auto_filter.ref = ws.dimensions
        for i, key in enumerate(headers, 1):
            ws.column_dimensions[get_column_letter(i)].width = 75 if key in ('reason', 'Value') else 24
        return ws

    counts = Counter(row['status'] for row in result.rows)
    reg = result.diagnostics['registration']
    summary = [['Image', result.diagnostics['inputs']['real']['name']],
               ['Listed components', len(result.rows)]]
    summary += [[status, counts[status]] for status in ['present', 'absent', 'uncertain', 'not-visible']]
    summary += [['Registration accepted', reg['accepted']], ['Registration method', reg.get('method', 'rejected')],
                ['Scores', 'Heuristic evidence, not calibrated probabilities.'],
                ['Scope', 'Single-view expected footprints; no calibrated physical dimensions.'],
                ['Review', 'Uncertain and not-visible entries are not proof of absence.'],
                ['Appearance changes', 'A modified or occluded head can preserve its outline; review the appearance_anomaly flag.']]
    sheet('Summary', ['Field', 'Value'], summary)
    keys = list(dict.fromkeys(key for row in result.rows for key in row))
    for title, selected in [('All Parts', result.rows),
            ('Review Required', [r for r in result.rows if r['status'] in ('uncertain', 'not-visible') or r.get('appearance_anomaly')])]:
        ws = sheet(title, keys, [[row.get(k) for k in keys] for row in selected])
        status_column = keys.index('status')+1
        colors = {'present':'E3F3E5', 'absent':'FBE4E4', 'uncertain':'FFF2CC', 'not-visible':'EEEEEE'}
        for row in range(2, ws.max_row+1):
            cell = ws.cell(row, status_column)
            cell.fill = PatternFill('solid', fgColor=colors[cell.value])
    sheet('Registration', ['Field', 'Value'], [[k, json.dumps(v) if isinstance(v, (list, dict)) else v] for k,v in reg.items()])
    sheet('Input Files', ['Input', 'Name', 'Bytes', 'SHA256'],
          [[key, value['name'], value['bytes'], value['sha256']] for key,value in result.diagnostics['inputs'].items()])
    wb.save(path)
