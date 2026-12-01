"""How `compare_results_all` puts the cells it derives onto each row.

The derived cells (`Cor: `, `TN: `, `... items`, `Precision: `, ...) are defined as what
`row[key] = value` leaves on the pandas row, one key after another, in the order the fields
are compared. That definition is not as plain as it reads: the row `iterrows` yields takes
its dtype from the values in that one row, and the dtype decides how a value is stored (a
row of text keeps `None` as NaN, a row of floats keeps `1` as `1.0`), which in turn decides
the dtype of the result column. These tests pin that outcome, the row a
`comparison_callback` receives, and the cost of producing both.
"""
import math
import random

import pandas as pd
import pytest

import llmvalidate.validation as v


class _KeyByKeyCells:
    """Reference for `validation._RowCells`: every cell is written with `row[key] = value`.

    This is the definition of the result, so it is what the real implementation is compared
    against. It is not usable in its place: each new key rebuilds the row.
    """

    def __init__(self, row, columns, casts):
        self.row = row

    def set(self, key, value):
        self.row[key] = value

    def finish(self):
        return self.row


def _cell(x):
    """A cell as (type, value) text, so `1` / `1.0` / `True` and `None` / NaN stay distinct."""
    if isinstance(x, float) and math.isnan(x):
        return f'{type(x).__name__}:nan'
    if isinstance(x, list):
        return 'list:[' + ', '.join(_cell(e) for e in x) + ']'
    return f'{type(x).__name__}:{x!r}'


def _frame_signature(df):
    """Everything a caller or a CSV file can observe of a frame."""
    return {
        'columns': [_cell(c) for c in df.columns],
        'columns index': (type(df.columns).__name__, str(df.columns.dtype), df.columns.name),
        'index': [_cell(i) for i in df.index],
        'index dtype': (str(df.index.dtype), df.index.name),
        'dtypes': [str(d) for d in df.dtypes],
        'cells': {str(c): [_cell(x) for x in df.iloc[:, n].tolist()] for n, c in enumerate(df.columns)},
        'csv': df.to_csv(),
    }


def _row_signature(row):
    """Everything a comparison_callback can observe of the row it is handed."""
    return {
        'type': type(row).__name__,
        'dtype': str(row.dtype),
        'name': _cell(row.name),
        'labels': [_cell(k) for k in row.index],
        'labels index': (type(row.index).__name__, str(row.index.dtype), row.index.name),
        'cells': [_cell(x) for x in row.tolist()],
        'attrs': dict(row.attrs),
    }


def _recording_callback(seen, mutate):
    """A comparison_callback that records the row it gets and then, if `mutate`, reads the
    derived cells, overwrites one and creates a field with its own counts."""
    def callback(row, i, raw_text_column_name):
        seen.append(('before', _cell(i), raw_text_column_name, _row_signature(row)))
        if mutate:
            correct = [k for k in row.index
                       if isinstance(k, str) and k.startswith('Cor: ') and not k.endswith(' items')]
            row['correct fields'] = sum(row[k] for k in correct if row[k] is not None and row[k] == row[k])
            if correct:
                row[correct[0]] = 5
            row['spans'] = ['s', str(i)]
            row['TP: spans'] = 1
            row['FP: spans'] = 0
            row['FN: spans'] = len(str(i)) % 2
            seen.append(('after', _row_signature(row)))
    return callback


def _outcome(make_frame, fields, hierarchy, callback_mode, through_validate):
    """Runs one scoring and returns everything observable about it, errors included."""
    df = make_frame()
    seen = []
    callback = None if callback_mode is None else _recording_callback(seen, mutate=callback_mode == 'mutate')
    outcome = {'seen by callback': seen}
    try:
        if through_validate:
            results, metrics = v.validate(df, fields, None, hierarchy=hierarchy, comparison_callback=callback)
            outcome['metrics'] = _frame_signature(metrics)
        else:
            results = v.compare_results_all(df, fields, hierarchy=hierarchy, comparison_callback=callback)
        outcome['results'] = _frame_signature(results)
    except Exception as e:
        outcome['error'] = (type(e).__name__, str(e))
    outcome['input afterwards'] = _frame_signature(df)
    return outcome


def _assert_same_as_key_by_key(monkeypatch, make_frame, fields, hierarchy={}, callback_mode=None,
                               through_validate=False):
    actual = _outcome(make_frame, fields, hierarchy, callback_mode, through_validate)
    with monkeypatch.context() as patched:
        patched.setattr(v, '_RowCells', _KeyByKeyCells)
        expected = _outcome(make_frame, fields, hierarchy, callback_mode, through_validate)
    assert actual == expected


# --- frames whose rows start out with different dtypes ---------------------------------

def _text_frame():
    """Text only. Under pandas 3 such rows are `str` rows, where an unlabelled first field
    leaves NaN (not None) in the leading derived cells of that row."""
    return pd.DataFrame({
        'raw_text': ['t0', 't1', 't2', 't3', 't4', 't5'],
        'site':       [None,  'lung', '-',   'Lung', None, 'colon'],
        'Res: site':  ['lung', 'lung', '',   'liver', None, None],
        'grade':      ['2',   None,  '-',   'high', None, '3'],
        'Res: grade': [2,     'low', 'low', 'HIGH', None, '3.0'],
        'stage':      ['IIa', 'II',  None,  '-',    None, 'IIa'],
        'Res: stage': ['II',  'IIa', 'II',  '-',    None, 'IIa'],
    }, index=pd.Index(['c0', 'c1', 'c2', 'c3', 'c4', 'c5'], name='Case No'))


def _float_frame():
    return pd.DataFrame({
        'size':      [1.0, 2.5, float('nan'), 4.0, -0.0],
        'Res: size': [1.0, 2.0, 3.0, float('nan'), 0.0],
        'dose':      [float('nan'), 1.0, 2.0, 2.0, float('nan')],
        'Res: dose': [1.0, 1.0, 2.5, float('nan'), float('nan')],
    })


def _int_frame():
    return pd.DataFrame({'n': [1, 2, 3, 4], 'Res: n': [1, 2, 0, 4], 'm': [5, 6, 7, 8], 'Res: m': [5, 0, 7, 0]})


def _bool_frame():
    return pd.DataFrame({
        'a': [True, False, True, False, True], 'Res: a': [True, True, False, False, True],
        'b': [False, False, True, True, True], 'Res: b': [True, False, False, True, True],
    })


def _mixed_frame():
    return pd.DataFrame({
        'note':        ['n0', 'n1', 'n2', 'n3', 'n4'],
        'flag':        [True, False, True, None, False],
        'Res: flag':   [True, True, False, False, None],
        'stage':       ['IIa', 'II', '-', None, 'x'],
        'Res: stage':  ['II', 'IIa', '', 'II', 'x'],
        'Res: stage confidence': ['High', 'Low', 'High', 'Low', None],
        'drugs':       [['a', 'b'], ['a'], [], None, '-'],
        'Res: drugs':  [['a', 'c'], ['a'], [], ['a'], ['b']],
        'dx':          [['tnbc'], ['bc'], ['tnbc', 'x'], 'tnbc', None],
        'Res: dx':     [['bc'], ['tnbc'], ['bc', 'y'], ['bc'], ['bc']],
    })


_MIXED_FIELDS = ['flag', 'stage', 'drugs', 'dx']
_MIXED_HIERARCHY = {'stage': {'IIa': 'II'}, 'dx': {'tnbc': 'bc'}, 'drugs': None}


def _datetime_frame():
    d = pd.to_datetime(['2020-01-01', '2020-01-02', '2020-01-03'])
    return pd.DataFrame({'d': d, 'Res: d': [d[0], d[0], d[2]]})


def _stale_count_frame():
    """Carries a 'Cor: site' count from an earlier scoring although some of those cases no
    longer have a label. Overwriting it with None leaves such a row holding nothing but text
    and missing cells, which pandas 3 reads as a text row the next time a cell is added."""
    return pd.DataFrame({
        'note':       ['n0', 'n1', 'n2'],
        'site':       [None, 'lung', None],
        'Res: site':  ['lung', 'lung', None],
        'Cor: site':  [1, 1, 0],
        'grade':      ['high', None, 'low'],
        'Res: grade': ['high', 'low', 'high'],
    })


def _with_columns(make_frame, convert):
    def make():
        df = make_frame()
        df.columns = convert(df.columns)
        return df
    return make


def _already_scored(make_frame, fields, hierarchy={}, drop=()):
    """A frame that already carries derived columns, as when a saved results file is scored
    again: those cells are overwritten in place rather than added."""
    def make():
        scored = v.compare_results_all(make_frame(), fields, hierarchy=hierarchy)
        return scored.drop(columns=[c for c in scored.columns if c.startswith(tuple(drop))])
    return make


_CASES = {
    'text': (_text_frame, ['site', 'grade', 'stage'], {}),
    'text with hierarchy': (_text_frame, ['stage', 'site', 'grade'], {'stage': {'IIa': 'II'}}),
    'text, nothing labelled': (lambda: _text_frame().assign(site=None, grade=None, stage=None),
                               ['site', 'grade', 'stage'], {}),
    'text, empty frame': (lambda: _text_frame().iloc[:0], ['site'], {}),
    'floats': (_float_frame, ['size', 'dose'], {}),
    'ints': (_int_frame, ['n', 'm'], {}),
    'bools': (_bool_frame, ['a', 'b'], {}),
    'datetimes': (_datetime_frame, ['d'], {}),
    'mixed': (_mixed_frame, _MIXED_FIELDS, _MIXED_HIERARCHY),
    'mixed, no hierarchy': (_mixed_frame, _MIXED_FIELDS, {}),
    'field that is not a column': (_mixed_frame, ['flag', 'ghost', 'stage'], {}),
    'field without its Res: column': (lambda: _mixed_frame().drop(columns=['Res: stage', 'Res: dx']),
                                      _MIXED_FIELDS, _MIXED_HIERARCHY),
    'no field has a Res: column': (lambda: _text_frame()[['raw_text', 'site', 'grade']], ['site', 'grade'], {}),
    'no fields': (_mixed_frame, [], {}),
    'field listed twice': (_text_frame, ['site', 'grade', 'site'], {}),
    # 'Cor: site items' is derived for 'site' and again as the count for 'site items'
    'derived keys that collide': (lambda: _text_frame().rename(columns={'grade': 'site items',
                                                                        'Res: grade': 'Res: site items'}),
                                  ['site', 'site items'], {}),
    'already scored, text': (_already_scored(_text_frame, ['site', 'grade', 'stage']),
                             ['site', 'grade', 'stage'], {}),
    'already scored, mixed': (_already_scored(_mixed_frame, _MIXED_FIELDS, _MIXED_HIERARCHY),
                              _MIXED_FIELDS, _MIXED_HIERARCHY),
    'partly scored, text': (_already_scored(_text_frame, ['site', 'grade', 'stage'], drop=('Mis: ', 'TN: ')),
                            ['site', 'grade', 'stage'], {}),
    'partly scored, floats': (_already_scored(_float_frame, ['size', 'dose'], drop=('Cor: ',)),
                              ['size', 'dose'], {}),
    'overwritten count on a row left with text only': (_stale_count_frame, ['site', 'grade'], {}),
    'object column labels': (_with_columns(_text_frame, lambda c: pd.Index(list(c), dtype=object)),
                             ['site', 'grade', 'stage'], {}),
    'named column labels': (_with_columns(_mixed_frame, lambda c: pd.Index(list(c), name='columns')),
                            _MIXED_FIELDS, _MIXED_HIERARCHY),
    'string-dtype column labels': (_with_columns(_text_frame, lambda c: pd.Index(list(c), dtype='string')),
                                   ['site', 'grade', 'stage'], {}),
    'categorical column labels': (_with_columns(_float_frame, lambda c: pd.CategoricalIndex(list(c))),
                                  ['size', 'dose'], {}),
}


@pytest.mark.parametrize('callback_mode', [None, 'read', 'mutate'])
@pytest.mark.parametrize('case', _CASES)
def test_rows_match_key_by_key_assignment(monkeypatch, case, callback_mode):
    """For every kind of row, the result frame and the row handed to the comparison_callback
    are exactly what key-by-key assignment produces: same columns in the same order, same
    index, same dtypes, same cell types (None vs NaN, 1 vs 1.0), same CSV text, and the same
    error where one is raised."""
    make_frame, fields, hierarchy = _CASES[case]
    _assert_same_as_key_by_key(monkeypatch, make_frame, fields, hierarchy, callback_mode)


@pytest.mark.parametrize('case', ['text', 'text with hierarchy', 'floats', 'ints', 'bools', 'mixed',
                                  'already scored, mixed'])
def test_validate_matches_key_by_key_assignment(monkeypatch, case):
    """The same holds end to end: validate returns the same results and metrics frames."""
    make_frame, fields, hierarchy = _CASES[case]
    _assert_same_as_key_by_key(monkeypatch, make_frame, fields, hierarchy, through_validate=True)


def _random_frame(seed):
    """A small frame of random shape: text, list, boolean and numeric fields in any mix,
    any share of unlabelled cells, some fields without a `Res: ` column."""
    rnd = random.Random(seed)
    rows = rnd.randint(1, 8)
    kinds = [rnd.choice(['text', 'list', 'bool', 'float', 'int', 'loose']) for _ in range(rnd.randint(1, 5))]
    if rnd.random() < 0.3:
        kinds = [rnd.choice(['text', 'bool', 'float', 'int'])] * len(kinds)  # one dtype for the whole frame
    values = {
        'text': ['a', 'b', 'c', '-', '', 'child', 'parent'],
        'list': [['a'], ['a', 'b'], [], '-', ['child'], ['parent', 'a'], 'b'],
        'bool': [True, False],
        'float': [1.0, 2.5, 3.0],
        'int': [1, 2, 3],
        'loose': ['1', 2, '2.0', 'x', 3.5],
    }
    unlabelled = rnd.choice([0, 0, 0.2, 0.6, 1.0])
    data, fields, hierarchy = {}, [], {}
    if rnd.random() < 0.5:
        data['raw_text'] = [f't{i}' for i in range(rows)]
    for n, kind in enumerate(kinds):
        field = f'f{n}'
        fields.append(field)
        expected = [rnd.choice(values[kind]) for _ in range(rows)]
        actual = [e if rnd.random() < 0.5 else rnd.choice(values[kind]) for e in expected]
        if kind != 'int':
            expected = [None if rnd.random() < unlabelled else e for e in expected]
            actual = [None if rnd.random() < 0.15 else a for a in actual]
        data[field] = expected
        if rnd.random() < 0.9:
            data['Res: ' + field] = actual
        if rnd.random() < 0.3:
            data[f'Res: {field} confidence'] = [rnd.choice(['High', 'Low', None]) for _ in range(rows)]
        if rnd.random() < 0.4:
            hierarchy[field] = {'child': 'parent'}
    return pd.DataFrame(data), fields, hierarchy


@pytest.mark.parametrize('seed', range(60))
def test_random_rows_match_key_by_key_assignment(monkeypatch, seed):
    """The same comparison over frames nobody picked by hand."""
    _, fields, hierarchy = _random_frame(seed)
    callback_mode = [None, 'read', 'mutate'][seed % 3]
    _assert_same_as_key_by_key(monkeypatch, lambda: _random_frame(seed)[0], fields, hierarchy, callback_mode)


# --- explicit expectations --------------------------------------------------------------

def _scored_example(callback=None):
    df = pd.DataFrame({
        'note':        ['n0', 'n1', 'n2', 'n3'],
        'flag':        [True, False, True, False],
        'Res: flag':   [True, True, False, False],
        'stage':       ['IIa', 'II', '-', None],
        'Res: stage':  ['II', 'IIa', '', 'II'],
        'Res: stage confidence': ['High', 'Low', 'High', 'Low'],
        'drugs':       [['a', 'b'], ['a'], [], None],
        'Res: drugs':  [['a', 'c'], ['a'], [], ['a']],
    }, index=pd.Index(['c1', 'c2', 'c3', 'c4'], name='Case No'))
    return v.compare_results_all(df, ['flag', 'stage', 'drugs'], hierarchy={'stage': {'IIa': 'II'}},
                                 comparison_callback=callback)


_NAN = float('nan')

# derived column -> (dtype, cells), in the order the columns come out
_EXPECTED_DERIVED = {
    'TP: flag': ('int64', [1, 0, 0, 0]),
    'FP: flag': ('int64', [0, 1, 0, 0]),
    'FN: flag': ('int64', [0, 0, 1, 0]),
    'TN: flag': ('int64', [0, 0, 0, 1]),
    'Cor: stage': ('float64', [0.0, 0.0, 0.0, _NAN]),
    'Inc: stage': ('float64', [0.0, 1.0, 0.0, _NAN]),
    'Mis: stage': ('float64', [0.0, 0.0, 0.0, _NAN]),
    'Spu: stage': ('float64', [0.0, 0.0, 0.0, _NAN]),
    'Par: stage': ('float64', [1.0, 0.0, 0.0, _NAN]),
    'TN: stage': ('float64', [0.0, 0.0, 1.0, _NAN]),
    'Cor: stage items': ('object', [[], [], [], None]),
    'Inc: stage items': ('object', [[], ['iia'], [], None]),
    'Mis: stage items': ('object', [[], [], [], None]),
    'Spu: stage items': ('object', [[], [], [], None]),
    'Par: stage items': ('object', [['iia'], [], [], None]),
    'Cor: drugs': ('float64', [1.0, 1.0, 0.0, _NAN]),
    'Mis: drugs': ('float64', [1.0, 0.0, 0.0, _NAN]),
    'Spu: drugs': ('float64', [1.0, 0.0, 0.0, _NAN]),
    'Cor: drugs items': ('object', [['a'], ['a'], [], None]),
    'Mis: drugs items': ('object', [['b'], [], [], None]),
    'Spu: drugs items': ('object', [['c'], [], [], None]),
    'Precision: drugs': ('float64', [0.5, 1.0, _NAN, _NAN]),
    'Recall: drugs': ('float64', [0.5, 1.0, _NAN, _NAN]),
    'F1 score: drugs': ('float64', [0.5, 1.0, _NAN, _NAN]),
    'F2 score: drugs': ('float64', [0.5, 1.0, _NAN, _NAN]),
}

_EXPECTED_COLUMN_ORDER = [
    'note',
    'flag', 'Res: flag', 'TP: flag', 'FP: flag', 'FN: flag', 'TN: flag',
    'stage', 'Res: stage', 'Res: stage confidence',
    'Cor: stage', 'Inc: stage', 'Mis: stage', 'Spu: stage', 'Par: stage', 'TN: stage',
    'Cor: stage items', 'Inc: stage items', 'Mis: stage items', 'Spu: stage items', 'Par: stage items',
    'drugs', 'Res: drugs',
    'Cor: drugs', 'Mis: drugs', 'Spu: drugs',
    'Cor: drugs items', 'Mis: drugs items', 'Spu: drugs items',
    'Precision: drugs', 'Recall: drugs', 'F1 score: drugs', 'F2 score: drugs',
]


def test_derived_columns_order_dtypes_and_cells():
    """A binary, a hierarchical scalar and a list field together: the exact column order,
    and for every derived column its dtype and cells. The unlabelled last case leaves NaN in
    the count columns (which makes them float) and None in the `items` columns."""
    res_df = _scored_example()

    assert list(res_df.columns) == _EXPECTED_COLUMN_ORDER
    assert list(res_df.index) == ['c1', 'c2', 'c3', 'c4']
    assert res_df.index.name == 'Case No'
    for column, (dtype, cells) in _EXPECTED_DERIVED.items():
        assert str(res_df[column].dtype) == dtype, column
        assert [_cell(x) for x in res_df[column].tolist()] == [_cell(x) for x in cells], column


def test_comparison_callback_sees_the_derived_cells_of_its_row():
    """The row a comparison_callback receives holds the input columns followed by every cell
    derived for that row, in the order they were derived, as a Series named after the case.
    What the callback then writes (an overwritten cell, a new one) is what the result holds."""
    seen = {}

    def callback(row, i, raw_text_column_name):
        seen[i] = (row.name, list(row.index), [_cell(x) for x in row.tolist()])
        if i == 'c2':
            row['Cor: stage'] = 7
        row['cells seen'] = len(row)

    res_df = _scored_example(callback)

    expected_labels = [
        'note', 'flag', 'Res: flag', 'stage', 'Res: stage', 'Res: stage confidence', 'drugs', 'Res: drugs',
        'TP: flag', 'TN: flag', 'FP: flag', 'FN: flag',
        'TN: stage', 'Cor: stage', 'Inc: stage', 'Mis: stage', 'Spu: stage', 'Par: stage',
        'Cor: stage items', 'Inc: stage items', 'Mis: stage items', 'Spu: stage items', 'Par: stage items',
        'Precision: drugs', 'Recall: drugs', 'F1 score: drugs', 'F2 score: drugs',
        'Cor: drugs', 'Mis: drugs', 'Spu: drugs', 'Cor: drugs items', 'Mis: drugs items', 'Spu: drugs items',
    ]
    assert list(seen) == ['c1', 'c2', 'c3', 'c4']
    for name, labels, _ in seen.values():
        assert labels == expected_labels
    assert [name for name, _, _ in seen.values()] == ['c1', 'c2', 'c3', 'c4']

    # a fully labelled case: counts are ints, items are lists
    assert seen['c1'][2] == [_cell(x) for x in [
        'n0', True, True, 'IIa', 'II', 'High', ['a', 'b'], ['a', 'c'],
        1, 0, 0, 0,
        0, 0, 0, 0, 0, 1,
        [], [], [], [], ['iia'],
        0.5, 0.5, 0.5, 0.5,
        1, 1, 1, ['a'], ['b'], ['c'],
    ]]
    # the case with no label for 'stage' and 'drugs': None for every count and item list,
    # NaN for the per-case scores (the label cells themselves are skipped: how pandas
    # spells a missing text cell is not this function's doing)
    assert seen['c4'][2][8:] == [_cell(x) for x in [
        0, 1, 0, 0,
        None, None, None, None, None, None,
        None, None, None, None, None,
        _NAN, _NAN, _NAN, _NAN,
        None, None, None, None, None, None,
    ]]

    # what the callback wrote is in the result
    assert res_df['Cor: stage'].tolist()[:3] == [0.0, 7.0, 0.0]
    assert res_df['cells seen'].tolist() == [len(expected_labels)] * 4


# --- cost ---------------------------------------------------------------------------------

def _labels_added_one_at_a_time(monkeypatch, df, fields):
    """How many times scoring `df` grows a pandas Series by a single new label."""
    added = 0
    setitem = pd.Series.__setitem__

    def counting_setitem(self, key, value):
        nonlocal added
        if isinstance(key, str) and key not in self.index:
            added += 1
        setitem(self, key, value)

    with monkeypatch.context() as patched:
        patched.setattr(pd.Series, '__setitem__', counting_setitem)
        v.compare_results_all(df, fields)
    return added


def _frame_with_copies(copies, rows, with_lists):
    """`copies` copies of the same fields (text, partly labelled text and, `with_lists`, a
    list field), so a wider frame holds more cells per row but no value a narrower one
    lacks. Without the list field every row is text only."""
    kinds = [
        ('site', ['lung', 'colon'], ['lung', 'liver']),
        ('grade', [None, 'high', '-'], ['low', 'high', '']),
        ('drugs', [['a', 'b'], [], None], [['a'], ['c'], ['a']]),
    ]
    data, fields = {}, []
    for n in range(copies):
        for kind, labels, results in kinds if with_lists else kinds[:2]:
            field = f'{kind} {n}'
            fields.append(field)
            data[field] = [labels[i % len(labels)] for i in range(rows)]
            data['Res: ' + field] = [results[i % len(results)] for i in range(rows)]
    return pd.DataFrame(data), fields


@pytest.mark.parametrize('with_lists', [True, False])
def test_rows_are_not_grown_one_cell_at_a_time(monkeypatch, with_lists):
    """Scoring four times as many fields must not grow each row four times as often.

    Adding a label to a pandas Series rebuilds the Series, so a row grown once per derived
    cell costs (cells per row) x (row width) per case, and the cells themselves are the row
    width: quadratic in the number of fields. The guard counts those single-label growths
    instead of timing them. A wall-clock ratio between a narrow and a wide frame was
    considered and rejected: at any size a test can afford, the fixed overhead pandas adds
    to each growth outweighs the part that depends on the width, so the ratio barely moves
    and a bound loose enough not to flake would also pass the quadratic version. The count
    is exact, the same on every machine, and off by the number of fields when the defect is
    back.

    A row may still be grown a fixed number of times (a value that changes the row's dtype
    is written straight to it), which is why the bound is on the *increase*: six times the
    fields must add less than one growth per case.
    """
    rows = 12
    narrow_frame = _frame_with_copies(1, rows, with_lists)
    wide_frame = _frame_with_copies(6, rows, with_lists)
    added_fields = len(wide_frame[1]) - len(narrow_frame[1])

    narrow = _labels_added_one_at_a_time(monkeypatch, *narrow_frame)
    wide = _labels_added_one_at_a_time(monkeypatch, *wide_frame)
    assert wide - narrow < rows

    # The count does see key-by-key growth: the reference grows a row at least once for
    # each field the wide frame adds.
    with monkeypatch.context() as patched:
        patched.setattr(v, '_RowCells', _KeyByKeyCells)
        key_by_key_narrow = _labels_added_one_at_a_time(patched, *narrow_frame)
        key_by_key_wide = _labels_added_one_at_a_time(patched, *wide_frame)
    assert key_by_key_wide - key_by_key_narrow >= rows * added_fields
