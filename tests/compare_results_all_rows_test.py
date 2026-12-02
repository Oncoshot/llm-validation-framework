"""How `compare_results_all` puts the cells it derives onto each row.

The derived cells (`Cor: `, `TN: `, `... items`, `Precision: `, ...) are set one after another
in the order the fields are compared, a key that already exists being overwritten where it
stands, exactly as `row[key] = value` would do on the pandas row. What differs from writing
them to the pandas row is how a value is represented: the row is built once, from the values
as they were set, so a count stays an `int` and the `None` of an undefined `... items` cell
stays `None`, where a pandas row stores what its dtype allows (a row of floats keeps `1` as
`1.0`, a row of text keeps `None` as NaN). An undefined count is NaN either way. The tests
compare with key-by-key assignment up to that representation, and pin what does not depend
on it: column names and order, the index, the row a `comparison_callback` receives, the
metrics, which cells are missing, the files written, and the cost of producing all of it.
"""
import csv
import io
import math
import random
import re

import numpy as np
import pandas as pd
import pytest

import llmvalidate.validation as v


def _key_by_key(patched):
    """Makes `compare_results_all` assign cells to the pandas row, while `patched` lasts.

    The function collects the cells of a row in what `_row_cells(row)` returns. Here that is
    the row itself, so each cell is assigned to the pandas row, which is the reference the
    results are compared against. It is not usable in its place: each new key rebuilds the
    row.
    """
    patched.setattr(v, '_row_cells', lambda row: row)


def _cell(x):
    """A cell as (type, value) text, so `1` / `1.0` / `True` and `None` / NaN stay distinct."""
    if isinstance(x, float) and math.isnan(x):
        return f'{type(x).__name__}:nan'
    if isinstance(x, list):
        return 'list:[' + ', '.join(_cell(e) for e in x) + ']'
    return f'{type(x).__name__}:{x!r}'


def _value(x, items=False):
    """A cell up to how it is represented: a number is the same number as an int, a float or
    a numpy scalar, NaN included. In an `items` cell, which holds a list or nothing, `None`
    and NaN are the same nothing; anywhere else they stay distinct. Anything else, and the
    difference between a number and a boolean, is kept as `_cell` has it."""
    if isinstance(x, list):
        return 'list:[' + ', '.join(_value(e) for e in x) + ']'
    if isinstance(x, float) and math.isnan(x):
        return 'nothing' if items else 'number:nan'
    if x is None and items:
        return 'nothing'
    if isinstance(x, (bool, np.bool_)):
        return f'bool:{bool(x)!r}'
    if isinstance(x, (int, float, np.number)):
        return f'number:{float(x)!r}'
    return _cell(x)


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


def _holds_items(label):
    return isinstance(label, str) and label.endswith(' items')


def _results_signature(df):
    """A results frame up to how its cells are represented (see `_value`): column names and
    order, the index, and every cell's value."""
    return {
        'columns': [_cell(c) for c in df.columns],
        'index': [_cell(i) for i in df.index],
        'index dtype': (str(df.index.dtype), df.index.name),
        'cells': {str(c): [_value(x, _holds_items(c)) for x in df.iloc[:, n].tolist()]
                  for n, c in enumerate(df.columns)},
    }


def _row_signature(row):
    """What a comparison_callback can observe of the row it is handed, up to how the cells
    are represented (see `_value`)."""
    return {
        'type': type(row).__name__,
        'name': _cell(row.name),
        'labels': [_cell(k) for k in row.index],
        'cells': [_value(x, _holds_items(k)) for k, x in zip(row.index, row.tolist())],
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


def _outcome(df, fields, hierarchy, callback_mode, through_validate):
    """Runs one scoring of `df` and returns everything observable about it, errors included."""
    seen = []
    callback = None if callback_mode is None else _recording_callback(seen, mutate=callback_mode == 'mutate')
    outcome = {'seen by callback': seen}
    try:
        if through_validate:
            results, metrics = v.validate(df, fields, None, hierarchy=hierarchy, comparison_callback=callback)
            outcome['metrics'] = _frame_signature(metrics)
        else:
            results = v.compare_results_all(df, fields, hierarchy=hierarchy, comparison_callback=callback)
        outcome['results'] = _results_signature(results)
    except Exception as e:
        outcome['error'] = (type(e).__name__, str(e))
    outcome['input afterwards'] = _frame_signature(df)
    return outcome


def _assert_same_as_key_by_key(monkeypatch, make_frame, fields, hierarchy={}, callback_mode=None,
                               through_validate=False):
    # both frames are made before the reference is switched on, so both runs get the same input
    df, same_df = make_frame(), make_frame()
    actual = _outcome(df, fields, hierarchy, callback_mode, through_validate)
    with monkeypatch.context() as patched:
        _key_by_key(patched)
        expected = _outcome(same_df, fields, hierarchy, callback_mode, through_validate)
    assert actual == expected


# --- frames whose rows start out with different dtypes ---------------------------------

def _text_frame():
    """Text only. Under pandas 3 such rows are `str` rows: assigned to one, the `None` of an
    unlabelled field is kept as NaN."""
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


def _float32_frame():
    return pd.DataFrame({
        'dose':      np.array([0.1, 0.5, 0.3], dtype=np.float32),
        'Res: dose': np.array([0.1, 0.5, 0.25], dtype=np.float32),
    })


def _numpy_scalar_frame():
    """NumPy scalars held in object columns: 0.1 is not exact in float32, so
    `np.float32(0.1)` and the Python float of the same cell compare differently with 0.1."""
    return pd.DataFrame({
        'dose':       [np.float32(0.1), '-', np.float32(0.5), None],
        'Res: dose':  ['0.1', '-', 0.5, '0.1'],
        'count':      pd.Series([np.int64(2), np.int64(3), None, np.int64(1)], dtype=object),
        'Res: count': ['2', 3.0, '1', None],
    })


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
    'float32': (_float32_frame, ['dose'], {}),
    'numpy scalars in object columns': (_numpy_scalar_frame, ['dose', 'count'], {}),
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
    are what key-by-key assignment produces, up to how a cell is represented (None or NaN,
    1 or 1.0): same columns in the same order, same index, same cell values, the same input
    frame afterwards, and the same error where one is raised."""
    make_frame, fields, hierarchy = _CASES[case]
    _assert_same_as_key_by_key(monkeypatch, make_frame, fields, hierarchy, callback_mode)


@pytest.mark.parametrize('case', ['text', 'text with hierarchy', 'floats', 'ints', 'bools', 'mixed',
                                  'already scored, mixed'])
def test_validate_matches_key_by_key_assignment(monkeypatch, case):
    """The same holds end to end, and the metrics frame validate returns is identical in
    every respect: columns, dtypes, cell types and CSV text."""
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
    # the case with no label for 'stage' and 'drugs': NaN for every count and per-case
    # score, None for every item list (the label cells themselves are skipped: how pandas
    # spells a missing text cell is not this function's doing)
    assert seen['c4'][2][8:] == [_cell(x) for x in [
        0, 1, 0, 0,
        _NAN, _NAN, _NAN, _NAN, _NAN, _NAN,
        None, None, None, None, None,
        _NAN, _NAN, _NAN, _NAN,
        _NAN, _NAN, _NAN, None, None, None,
    ]]

    # what the callback wrote is in the result
    assert res_df['Cor: stage'].tolist()[:3] == [0.0, 7.0, 0.0]
    assert res_df['cells seen'].tolist() == [len(expected_labels)] * 4


# --- input cells ----------------------------------------------------------------------------

def test_numpy_scalar_label_is_scored_as_the_stored_value():
    """A label stored as `np.float32(0.1)` is compared as that value, not as the Python
    float it converts to (0.10000000149011612, which is not 0.1): the case is correct
    exactly when the stored label equals the parsed prediction."""
    label = np.float32(0.1)
    df = pd.DataFrame({'dose': [label, '-'], 'Res: dose': ['0.1', '-']})

    res_df, metrics_df = v.validate(df, ['dose'], None)

    correct = int(label == 0.1)
    assert res_df['Cor: dose'].tolist() == [correct, 0]
    assert res_df['Inc: dose'].tolist() == [1 - correct, 0]
    assert res_df['TN: dose'].tolist() == [0, 1]
    assert metrics_df.set_index('field').loc['dose', 'cor'] == correct
    assert _cell(res_df['dose'].tolist()[0]) == _cell(label)


@pytest.mark.parametrize('make_frame, expected', [
    (_numpy_scalar_frame, ['float32:np.float32(0.1)', "str:'0.1'", 'int64:np.int64(2)', "str:'2'"]),
    (_float32_frame, ['float32:np.float32(0.1)', 'float32:np.float32(0.1)']),
    (_float_frame, ['float64:np.float64(1.0)', 'float64:np.float64(1.0)', 'float64:nan', 'float64:np.float64(1.0)']),
    (_int_frame, ['int64:np.int64(1)', 'int64:np.int64(1)', 'int64:np.int64(5)', 'int64:np.int64(5)']),
    (_bool_frame, ['bool:np.True_', 'bool:np.True_', 'bool:np.False_', 'bool:np.True_']),
], ids=['numpy scalars in object columns', 'float32', 'floats', 'ints', 'bools'])
def test_input_cells_reach_the_comparison_callback_as_stored(make_frame, expected):
    """The input cells of the row a comparison_callback receives are the values the frame
    holds for that case, NumPy scalars included: here those of the first case."""
    df = make_frame()
    seen = []

    v.compare_results_all(df, [], comparison_callback=lambda row, i, raw: seen.append([_cell(x) for x in row.tolist()]))

    assert seen[0] == expected
    assert seen[0] == [_cell(df.iloc[0][c]) for c in df.columns]


# --- not-applicable cells -----------------------------------------------------------------
#
# A cell that does not apply to a case is NaN where it would hold a number (a count or TN
# for a case with no label, a per-case score with nothing to divide by) and None where it
# would hold a list (the `items` of such a case). Either way it must be an empty cell in the
# files and be left out of the sums and means of the metrics, never counted as zero and
# never written as text.

_NOT_APPLICABLE_AS_TEXT = re.compile(r'nan|none|null|<na>|nat\b', re.IGNORECASE)


def _labelled_frame():
    """Every case labelled (as `bootstrap_CI` requires), with cells that still do not apply:
    no TN for the list field, and no per-case scores where label and result are both empty."""
    return pd.DataFrame({
        'note':       ['n0', 'n1', 'n2', 'n3', 'n4', 'n5'],
        'site':       ['lung', 'colon', '-', 'lung', '-', 'IIa'],
        'Res: site':  ['lung', 'liver', '', None, 'lung', 'II'],
        'drugs':      [['a', 'b'], ['a'], [], [], ['c'], ['a']],
        'Res: drugs': [['a', 'c'], ['a'], [], ['a'], [], ['a']],
    })


_NOT_APPLICABLE_CASES = {
    **{case: _CASES[case] for case in ['text', 'text with hierarchy', 'text, nothing labelled', 'floats', 'ints',
                                       'bools', 'mixed', 'mixed, no hierarchy', 'already scored, mixed']},
    'text, one field never labelled': (lambda: _text_frame().assign(grade=None), ['site', 'grade', 'stage'], {}),
    'text with confidence': (lambda: _text_frame().assign(**{'Res: site confidence': ['High', 'Low', 'High', None, 'Low', 'High']}),
                             ['site', 'grade', 'stage'], {'stage': {'IIa': 'II'}}),
    'every case labelled': (_labelled_frame, ['site', 'drugs'], {'site': {'IIa': 'II'}}),
}


def _validated_to_files(folder, df, fields, hierarchy, callback_mode):
    """validate writing its files: (results frame, metrics frame, results text, metrics text)."""
    callback = None if callback_mode is None else _recording_callback([], mutate=callback_mode == 'mutate')
    results, metrics = v.validate(df, fields, None, output_folder=str(folder), file_prefix='run',
                                  hierarchy=hierarchy, comparison_callback=callback)
    return (results, metrics,
            (folder / 'run results.csv').read_text(encoding='utf-8'),
            (folder / 'run metrics.csv').read_text(encoding='utf-8'))


@pytest.mark.parametrize('callback_mode', [None, 'mutate'])
@pytest.mark.parametrize('case', _NOT_APPLICABLE_CASES)
def test_not_applicable_cells_match_key_by_key_assignment(monkeypatch, tmp_path, case, callback_mode):
    """Whether a not-applicable cell is held as None or as NaN changes nothing that comes
    out: the same cells are missing in the results frame, the same cells are empty in the
    results file and none reads nan / None / <NA>, and the metrics (frame and file) are
    identical to those key-by-key assignment gives."""
    make_frame, fields, hierarchy = _NOT_APPLICABLE_CASES[case]
    df, same_df = make_frame(), make_frame()
    results, metrics, results_text, metrics_text = _validated_to_files(
        tmp_path / 'actual', df, fields, hierarchy, callback_mode)
    with monkeypatch.context() as patched:
        _key_by_key(patched)
        expected_results, expected_metrics, expected_results_text, expected_metrics_text = _validated_to_files(
            tmp_path / 'expected', same_df, fields, hierarchy, callback_mode)

    assert list(results.columns) == list(expected_results.columns)
    assert results.isna().to_numpy().tolist() == expected_results.isna().to_numpy().tolist()

    rows = list(csv.reader(io.StringIO(results_text)))
    expected_rows = list(csv.reader(io.StringIO(expected_results_text)))
    assert rows[0] == expected_rows[0]
    assert [[cell == '' for cell in row] for row in rows] == [[cell == '' for cell in row] for row in expected_rows]
    assert any(cell == '' for row in rows[1:] for cell in row) or case in ('ints', 'bools')
    assert [cell for row in rows[1:] for cell in row if _NOT_APPLICABLE_AS_TEXT.search(cell)] == []

    assert metrics_text == expected_metrics_text
    assert _frame_signature(metrics) == _frame_signature(expected_metrics)
    assert [cell for row in csv.reader(io.StringIO(metrics_text)) for cell in row
            if _NOT_APPLICABLE_AS_TEXT.search(cell)] == []


def test_not_applicable_cells_are_written_empty(tmp_path):
    """Text fields only, a case without labels ('c2') and a field no case has a label for
    ('grade'): the exact files. The unlabelled cells are empty, 'grade' has zero labelled
    cases and no scores rather than scores of zero, and 'site' and 'stage' are scored on
    their three labelled cases."""
    df = pd.DataFrame({
        'note':        ['n0', 'n1', 'n2', 'n3'],
        'site':        ['lung', None, '-', 'colon'],
        'Res: site':   ['lung', 'lung', '', 'liver'],
        'grade':       [None, None, None, None],
        'Res: grade':  ['low', None, 'high', 'low'],
        'stage':       ['IIa', None, 'II', '-'],
        'Res: stage':  ['II', 'II', 'II', '-'],
    }, index=pd.Index(['c1', 'c2', 'c3', 'c4'], name='Case No'))

    results, metrics, results_text, metrics_text = _validated_to_files(
        tmp_path, df, ['site', 'grade', 'stage'], {'stage': {'IIa': 'II'}}, None)

    assert results_text.splitlines()[1:] == [
        "c1,n0,lung,lung,1.0,0.0,0.0,0.0,0.0,['lung'],[],[],[],,low,,,,,,,,,,IIa,II,0.0,0.0,0.0,0.0,1.0,0.0,[],[],[],[],['iia']",
        "c2,n1,,lung,,,,,,,,,,,,,,,,,,,,,,II,,,,,,,,,,,",
        "c3,n2,-,,0.0,0.0,0.0,0.0,1.0,[],[],[],[],,high,,,,,,,,,,II,II,1.0,0.0,0.0,0.0,0.0,0.0,['ii'],[],[],[],[]",
        "c4,n3,colon,liver,0.0,1.0,0.0,0.0,0.0,[],['liver'],[],[],,low,,,,,,,,,,-,-,0.0,0.0,0.0,0.0,0.0,1.0,[],[],[],[],[]",
    ]
    assert metrics_text.splitlines() == [
        'field,labeled cases,field-present cases,TN,precision (micro),recall (micro),F1 score (micro),'
        'F2 score (micro),specificity,cor,inc,mis,spu,par',
        'exceptions,4,,,,,,,,,,,,',
        'site,3,2.0,1.0,0.5,0.5,0.5,0.5,1.0,1.0,1.0,0.0,0.0,',
        'grade,0,0.0,0.0,,,,,,0.0,0.0,0.0,0.0,',
        'stage,3,2.0,1.0,0.75,0.75,0.75,0.75,1.0,1.0,0.0,0.0,0.0,1.0',
    ]

    # in memory: every derived cell of the unlabelled case and of the unlabelled field is missing
    derived = [c for c in results.columns if c.split(': ')[0] in ('Cor', 'Inc', 'Mis', 'Spu', 'Par', 'TN')]
    assert results.loc['c2', derived].isna().all()
    assert results[[c for c in derived if 'grade' in c]].isna().all().all()
    assert results[[c for c in derived if 'grade' not in c]].drop(index='c2').notna().all().all()
    # the counts of the field nobody labelled are numeric columns all the same
    counts = [c for c in derived if not c.endswith(' items')]
    assert [str(results[c].dtype) for c in counts] == ['float64'] * len(counts)
    assert set(counts) <= set(results.select_dtypes('number').columns)
    assert metrics.set_index('field').loc['grade', ['precision (micro)', 'recall (micro)', 'specificity']].isna().all()


def _frame_with_an_unlabelled_case(kind):
    """Two cases, the second with no label for 'a': (frame, fields)."""
    if kind == 'text':
        return pd.DataFrame({'a': ['x', None], 'Res: a': ['x', 'y']}), ['a']
    if kind == 'numeric':
        return pd.DataFrame({'a': [1.0, float('nan')], 'Res: a': [1.0, 2.0]}), ['a']
    if kind == 'binary':
        return pd.DataFrame({'a': [True, None], 'Res: a': [True, False]}), ['a']
    return pd.DataFrame({'note': ['n0', 'n1'], 'a': ['x', None], 'Res: a': ['x', 'y'],
                         'flag': [True, False], 'Res: flag': [True, True],
                         'drugs': [['d'], ['d']], 'Res: drugs': [['d'], []]}), ['a', 'flag', 'drugs']


@pytest.mark.parametrize('kind', ['text', 'numeric', 'binary', 'mixed'])
def test_comparison_callback_can_calculate_with_undefined_counts(kind):
    """The counts of a case with no label are NaN on the row a comparison_callback gets,
    whatever else the frame holds, so adding and comparing them gives NaN and False instead
    of raising. The `items` cells of such a case are None."""
    df, fields = _frame_with_an_unlabelled_case(kind)
    counts = ['TP: a', 'TN: a', 'FP: a', 'FN: a'] if kind == 'binary' else \
             ['Cor: a', 'Inc: a', 'Mis: a', 'Spu: a', 'TN: a']
    seen = {}

    def callback(row, i, raw_text_column_name):
        seen[i] = {
            'cells': [_cell(row[c]) for c in counts],
            'sum': _cell(row[counts[0]] + row[counts[1]]),
            'positive': [bool(row[c] > 0) for c in counts],
            'missing': [bool(pd.isna(row[c])) for c in counts],
            'items': [_cell(row[c]) for c in row.index if c.endswith('a items')],
        }
        row['counted: a'] = sum(row[c] for c in counts)

    res_df = v.compare_results_all(df, fields, comparison_callback=callback)

    assert seen[1]['cells'] == ['float:nan'] * len(counts)
    assert seen[1]['sum'] == 'float:nan'
    assert seen[1]['positive'] == [False] * len(counts)
    assert seen[1]['missing'] == [True] * len(counts)
    assert seen[1]['items'] == ([] if kind == 'binary' else ['NoneType:None'] * 4)
    # the labelled case holds plain counts
    assert seen[0]['cells'] == ['int:1'] + ['int:0'] * (len(counts) - 1)
    assert seen[0]['missing'] == [False] * len(counts)

    assert [_cell(x) for x in res_df['counted: a'].tolist()] == ['float:1.0', 'float:nan']
    assert [str(res_df[c].dtype) for c in counts] == ['float64'] * len(counts)


# --- duplicate column names ---------------------------------------------------------------

def _frame_with_duplicate_columns(duplicated):
    df = pd.DataFrame([['n0', 'm0', 'x', 'x', 'k0'], ['n1', 'm1', 'y', 'z', 'k1']])
    df.columns = {
        'unscored': ['note', 'note', 'a', 'Res: a', 'other'],
        'label': ['a', 'a', 'b', 'Res: a', 'Res: b'],
        'result': ['a', 'b', 'Res: a', 'Res: a', 'Res: b'],
        'several': ['note', 'note', 'a', 'Res: a', 'Res: a'],
    }[duplicated]
    return df


@pytest.mark.parametrize('duplicated, named', [
    ('unscored', "['note']"), ('label', "['a']"), ('result', "['Res: a']"), ('several', "['note', 'Res: a']"),
])
@pytest.mark.parametrize('through_validate', [False, True])
def test_duplicate_column_names_are_refused(duplicated, named, through_validate):
    """A frame with a column name used twice is not scored, whichever column it is, by
    either entry point: the error names every duplicated name once."""
    df = _frame_with_duplicate_columns(duplicated)
    with pytest.raises(ValueError) as error:
        if through_validate:
            v.validate(df, ['a'], None)
        else:
            v.compare_results_all(df, ['a'])
    assert str(error.value) == f'Please remove duplicate column names: {named}'


def test_duplicate_column_names_are_refused_before_structuring():
    """validate reports duplicate column names before it calls structure_callback."""
    calls = []
    df = _frame_with_duplicate_columns('unscored').drop(columns=['Res: a'])

    with pytest.raises(ValueError, match='Please remove duplicate column names'):
        v.validate(df, ['a'], lambda row, i, raw_text_column_name: calls.append(i) or {'a': 'x'})
    assert calls == []


@pytest.mark.parametrize('case', ['ints', 'bools', 'every case labelled'])
def test_bootstrap_matches_key_by_key_assignment(monkeypatch, case):
    """bootstrap_CI resamples the results frame and aggregates each sample with get_metrics:
    the intervals are identical to those from results made by key-by-key assignment."""
    make_frame, fields, hierarchy = _NOT_APPLICABLE_CASES[case]
    df, same_df = make_frame(), make_frame()
    results = v.compare_results_all(df, fields, hierarchy=hierarchy)
    with monkeypatch.context() as patched:
        _key_by_key(patched)
        expected_results = v.compare_results_all(same_df, fields, hierarchy=hierarchy)

    actual = v.bootstrap_CI(results, fields, n_bootstrap=40)
    expected = v.bootstrap_CI(expected_results, fields, n_bootstrap=40)
    assert _frame_signature(actual) == _frame_signature(expected)
    assert list(actual['field'])[1:-1] == fields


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

    The bound is on the *increase*: six times the fields must add less than one growth per
    case.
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
        _key_by_key(patched)
        key_by_key_narrow = _labels_added_one_at_a_time(patched, *narrow_frame)
        key_by_key_wide = _labels_added_one_at_a_time(patched, *wide_frame)
    assert key_by_key_wide - key_by_key_narrow >= rows * added_fields
