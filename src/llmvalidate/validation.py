from datetime import datetime
import math
from ast import literal_eval
import string
import pandas as pd
import numpy as np
import time
import os
import concurrent.futures as cf
from tqdm import tqdm
from .cells import FACET_SUFFIXES, NO_FINDING, is_no_finding, is_unlabelled
from .utils import convert_lists, infer_fields

def compare_results_binary(expected, actual):
    """Compares boolean labels and returns confusion matrix counts."""

    if (is_expected_undefined(expected)):
        return {'TP': None, 'TN': None, 'FP': None, 'FN': None}

    # Fully-labelled binary columns get re-inferred to numpy bool dtype by convert_lists,
    # so iterrows yields numpy.bool_ scalars; normalize those to native bool because the
    # identity checks below (is True / is False) fail for numpy.bool_ (ONC-12248).
    if isinstance(expected, np.bool_):
        expected = bool(expected)
    if isinstance(actual, np.bool_):
        actual = bool(actual)

    TP = 1 if expected is True and actual is True else 0
    FN = 1 if expected is True and actual is not True else 0 
    TN = 1 if expected is False and actual is False else 0
    FP = 1 if expected is False and actual is not False else 0

    return {"TP": TP, "TN": TN, "FP": FP, "FN": FN}

def calculate_binary_metrics(TP, FP, FN, TN):
    """Computes precision, recall, F1, F2, accuracy and specificity from confusion matrix counts."""
    
    # arithmetic operations with None cause exception
    # arithmetic operations with NaN result in NaN without exception
    # change None with NaN, to make sure there is no exception, 
    # but non-numbers (None and NaN) are handled properly
    # we dont want to receive a number (even 0) if there is non-number operand
    if TP is None:
        TP = np.nan

    if FP is None:
        FP = np.nan

    if FN is None:
        FN = np.nan

    if TN is None:
        TN = np.nan

    precision = TP / (TP + FP) if (TP + FP) > 0 else np.nan
    recall    = TP / (TP + FN) if (TP + FN) > 0 else np.nan

    # F-beta score calculation: F_beta = (1 + beta^2) * (precision * recall) / ((beta^2 * precision) + recall)
    f1_score  = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else np.nan
    f2_score = 5 * precision * recall / (4 * precision + recall) if (precision + recall) > 0 else np.nan
    
    accuracy  = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) > 0 else np.nan
    specificity = TN / (TN + FP) if (TN + FP) > 0 else np.nan  # TN rate

    return precision, recall, f1_score, f2_score, accuracy, specificity

class _RowCells:
    """Adds derived cells to one row of `compare_results_all`.

    `set(key, value)` leaves the row exactly as `row[key] = value` would, but a pandas Series
    takes a new key by being rebuilt, which costs time proportional to its width. So new
    cells are held back and appended in one step (`finish`, or earlier when something has to
    be written straight to the row), keeping the cost of a cell independent of how wide the
    row already is.

    What the row stores for a value depends on the row's dtype: a row of text keeps `None`
    as NaN and stays text, a row of floats keeps `1` as `1.0`, and the first value that does
    not fit turns the whole row into objects. `iterrows` picks that dtype per row from the
    values in it, so it is not a property of the frame. The answer for a plain number or
    `None` is therefore asked of pandas itself, on a one-cell stand-in for the row, and
    remembered per (dtype, value) in `casts`, which the caller shares between rows.

    The stand-in is only as good as the claim that the dtype and the value decide the
    answer. That holds while cells are only ever appended: the row then still contains what
    gave it its dtype. Once a cell that already exists is overwritten it need not, so from
    there on every cell of that row is written straight to it.
    """

    __slots__ = ('row', '_columns', '_casts', '_added', '_pending', '_appending')

    # values whose stored form depends on nothing but the row dtype and the value
    _MEMOISED_TYPES = (int, float, bool, type(None))

    def __init__(self, row, columns, casts):
        self.row = row          # every cell set so far that is not in _pending
        self._columns = columns # the labels `row` came with, as a set
        self._casts = casts     # (dtype, type, repr) -> (row keeps its dtype, stored value)
        self._added = set()     # keys set here that `row` did not come with
        self._pending = {}      # new cells in the order set, already in their stored form
        # Appending keeps the labels as they are only for a plain index of objects or
        # strings; any other kind of column index is left to pandas, cell by cell.
        labels = row.index
        self._appending = type(labels) is pd.Index and (
            labels.dtype == object or isinstance(labels.dtype, pd.StringDtype))

    def set(self, key, value):
        if self._appending and key not in self._added and key not in self._columns:
            self._added.add(key)
            if type(value) is list:
                if self.row.dtype == object:        # an object row stores a list as it is
                    self._pending[key] = value
                    return
            elif type(value) in self._MEMOISED_TYPES:
                keeps_dtype, stored = self._cast(key, value)
                if keeps_dtype:
                    self._pending[key] = stored
                    return
            # anything else is a new cell that pandas adds, changing the row's dtype if
            # the value calls for it
        else:
            self._appending = False                 # an existing cell is overwritten
        self._flush()
        self.row[key] = value

    def finish(self):
        """Returns the row with every cell set on it."""
        self._flush()
        return self.row

    def _cast(self, key, value):
        """(whether the row keeps its dtype when `value` is added, the value as stored)"""
        row = self.row
        dtype = row.dtype
        memo_key = (dtype, type(value), repr(value))
        cast = self._casts.get(memo_key)
        if cast is None:
            # The stand-in holds the kind of cell that gives a row this dtype: text for a
            # text row, and for an object row a cell that is neither text nor missing, which
            # is what keeps pandas from reading the row as text. For a numeric row the cell
            # is immaterial. A row of any other dtype gets no stand-in: pandas adds the cell.
            if isinstance(dtype, pd.StringDtype):
                stand_in = 'text'
            elif isinstance(dtype, np.dtype) and dtype.kind in 'Obiuf':
                stand_in = 0
            else:
                stand_in = None
            cast = (False, None)
            if stand_in is not None:
                probe = pd.Series([stand_in], index=row.index[:1], dtype=dtype)
                probe[key] = value
                cast = (probe.dtype == dtype, probe.iloc[-1])
            self._casts[memo_key] = cast
        return cast

    def _flush(self):
        if self._pending:
            row = self.row
            labels = row.index
            cells = pd.Series(list(self._pending.values()), dtype=row.dtype, name=row.name)
            grown = pd.concat([row, cells], ignore_index=True)
            # Spelled out with the dtype of the existing labels: joining two indexes lets
            # pandas infer a dtype for the result, which need not be the one they had.
            grown.index = pd.Index(list(labels) + list(self._pending),
                                   dtype=labels.dtype, name=labels.name)
            self.row = grown.__finalize__(row)
            self._pending = {}


def compare_results_all(df, fields, hierarchy={}, comparison_callback=None, raw_text_column_name: str = "raw_text"):
    """ For each case from df calls and for each field from 'fields' compares results with 'Res: '+field
        and adds columns 'Inc: '+field, 'Cor: '+field, 'Mis: '+field, 'Spu: '+field, 'Par: '+field
        Input
            'df' - pandas dataframe with input, labeled data and results in 'Res: ' columns
            'fields' - fields to compare results
            'hierarchy' - A PER-FIELD nested dictionary {field_name: {child: parent}} for partial
                match. Each field is scored against its own {child: parent} map; fields absent from
                'hierarchy' get no partial matching (default {} = no partial matching for any field).
            - **comparison_callback (callable, optional)**:
                A callback function that will be applied to each row to generate comparison results.

        Returns pandas data frame same as df but with added columns:
            'Cor: ' for Correct
            'Inc: ' for Incorrect (scalar fields; for list fields only when the field has a hierarchy entry)
            'Mis: ' for Missing
            'Spu: ' for Spurious
            'Par: ' for Partial (only when the field has a hierarchy entry)
            'TN: ' for True Negative (scalar fields only; not defined for list fields)
    """

    fields = [f for f in fields if f in df] #ignore fields which are not in columns (they may be added later by comparison_callback)

    # hierarchy is a per-field map {field: {child: parent}}; fail fast with a clear
    # message if a caller passes a flat {child: parent} (the pre-1.0 shape) or any
    # non-dict value, rather than a cryptic .items() error deep in the row loop.
    # None is tolerated per field (treated as "no hierarchy for this field").
    bad_hierarchy = {f: v for f, v in hierarchy.items() if v is not None and not isinstance(v, dict)}
    if bad_hierarchy:
        raise TypeError(
            "hierarchy must be a per-field map {field: {child: parent}}; "
            f"these entries are not dicts: {sorted(bad_hierarchy)}"
        )

    # Determine which fields are binary by looking at the unique non-empty expected values.
    binary_fields = {}
    for field in fields:
        binary_fields[field] = pd.api.types.is_bool_dtype(pd.api.types.infer_dtype(df[field].dropna()))

    # Determine which fields are list fields (any label or result value is a list).
    # TN is only defined for scalar fields, so list fields never get a 'TN: ' column.
    list_fields = {}
    for field in fields:
        is_list = df[field].map(type).eq(list).any()
        res_col = 'Res: ' + field
        if not is_list and res_col in df.columns:
            is_list = df[res_col].map(type).eq(list).any()
        list_fields[field] = is_list

    # Create a list to store modified rows
    modified_rows = []
    # shared by every row's _RowCells
    columns = frozenset(df.columns)
    casts = {}
    # Iterate over the rows of the DataFrame
    for i, row in df.iterrows():
        cells = _RowCells(row, columns, casts)

        for field in fields:
            # Read through cells.row: it is the row as written so far. A cell still held
            # back is never one read here: it is not a column of df, as every field is,
            # and no derived key starts with 'Res: '.
            expected = cells.row[field]

            if 'Res: ' + field not in cells.row:
                continue

            actual = cells.row['Res: ' + field]

            # Shape already validated up front; None/missing -> no hierarchy for this field.
            field_hierarchy = hierarchy.get(field) or {}

            if binary_fields[field]:
                # For binary fields, use the binary comparison function.
                res = compare_results_binary(expected, actual)
                res_items = {}
            else:
                res_items = compare_results(expected, actual, field_hierarchy)

                # Convert lists to counts, preserving None values
                res = {key: len(value) if value is not None else None for key, value in res_items.items()}

                if isinstance(expected, list) or isinstance(actual, list):
                    # if comparing lists then calculate metrics at the individual case level (for scalars it doesn't make sense)
                    TN_case = None # TN for lists is not defined

                    precision, recall, f1_score, f2_score, specificity = calculate_metrics(
                        res['Correct'], res['Partial'], res['Incorrect'], res['Spurious'], res['Missing'], TN_case
                    )

                    cells.set('Precision: ' + field, precision)
                    cells.set('Recall: ' + field, recall)
                    cells.set('F1 score: ' + field, f1_score)
                    cells.set('F2 score: ' + field, f2_score)

                    if not field_hierarchy:
                        #we don't want useless columns if no hierarchy for this field anyway
                        del res['Incorrect'] #incorrect appear only if parent mismatch (only for lists)
                        del res_items['Incorrect']

                if not field_hierarchy:
                    #we don't want useless columns if no hierarchy for this field anyway
                    del res['Partial']      #partial appear only if parent match
                    del res_items['Partial']

                if not list_fields[field]:
                    # Scalar field: report per-case TN so true negatives (field correctly
                    # left empty) are visible row by row. TN = 1 if the case was labeled
                    # as "No information" (label '-') AND the prediction is empty.
                    # None (undefined) when the case was not labeled for this field.
                    # TN is not defined for list fields (see get_metrics).
                    if res['Correct'] is None:
                        cells.set('TN: ' + field, None)
                        #row['TN: ' + field + ' items'] = None
                    else:
                        TN_case = 1 if (is_scalar_empty(normalize(expected))
                                        and is_scalar_empty(normalize(actual))) else 0
                        cells.set('TN: ' + field, TN_case)
                        # a TN case has no extracted item: the matched "item" is the
                        # no-information marker itself therefore pointless to add
                        # row['TN: ' + field + ' items'] = ['-'] if TN_case else []

            # Iterate over the key-value pairs in the result dictionary
            for key, value in res.items():
                # Create a new column in the DataFrame using the key
                # Assign the corresponding value to the column
                cells.set(key[:3] + ': ' + field, value)

            # Iterate over the key-value pairs in the result items dictionary
            for key, value in res_items.items():
                # Create a new column in the DataFrame using the key
                # Assign the corresponding value to the column
                cells.set(key[:3] + ': ' + field + ' items', value)

        # The callback gets the finished row: the input columns followed by every cell
        # derived above. It may read it, overwrite cells and add its own.
        row = cells.finish()

        if comparison_callback:
            comparison_callback(row, i, raw_text_column_name)

        # Append the modified row to the list
        modified_rows.append(row)

    # Recreate the DataFrame with the updated rows
    res_df = pd.DataFrame(modified_rows)
    res_df.index = df.index

    res_df = _reorder_result_columns(res_df)

    return res_df

def calculate_metrics(cor, par, inc, spu, mis, TN):
    """
    Computes precision, recall, and F1 score.
    """
    # https://www.davidsbatista.net/blog/2018/05/09/Named_Entity_Evaluation/#:~:text=When%20you%20train%20a%20NER,to%20tune%20a%20NER%20system.
    partial_weight = 0.5

    # arithmetic operations with None cause exception
    # arithmetic operations with NaN result in NaN without exception
    # change None with NaN, to make sure there is no exception, 
    # but non-numbers (None and NaN) are handled properly
    # we dont want to receive a number (even 0) if there is non-number operand
    if cor is None:
        cor = np.nan

    if par is None:
        par = np.nan

    if inc is None:
        inc = np.nan

    if spu is None:
        spu = np.nan

    if mis is None:
        mis = np.nan

    if TN is None:
        TN = np.nan  

    # Ensure denominator is not zero before division
    denominator_precision = cor + inc + par + spu
    if denominator_precision == 0:
        precision = np.nan
    else:
        # Of all values extracted, how many were right?
        precision = (cor + partial_weight * par) / denominator_precision  # TP / (TP + FP)

    denominator_recall = cor + inc + par + mis
    if denominator_recall == 0:
        recall = np.nan
    else:
        # Of all cases with information about value, how many did we extract?
        recall = (cor + partial_weight * par) / denominator_recall  # TP / (TP + FN)

    if precision == 0 or recall == 0:
        f1_score = f2_score = 0  # if any zero then f1 = 0
    else:
        # F-beta score calculation: F_beta = (1 + beta^2) * (precision * recall) / ((beta^2 * precision) + recall)
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else np.nan
        f2_score = 5 * precision * recall / (4 * precision + recall) if (precision + recall) > 0 else np.nan

    denom_specificity = TN + spu
    if denom_specificity == 0:
        specificity = np.nan
    else:
        # Of all cases with no information about value, how many were correctly left empty?
        specificity = TN / denom_specificity # TN / (TN + FP)

    return precision, recall, f1_score, f2_score, specificity

def _confidence_column(field, columns):
    """The `Res: ... confidence` column used to bin `field`, or None.

    Prefer the field's own `Res: <field> confidence`. If absent and `<field>` is a coded
    facet (`<base>-value` / `<base>-code`), fall back to the parent `Res: <base> confidence`
    so both facets of a coded concept share the single confidence column emitted by
    flatten_structured_result. Non-facet fields are unaffected (they only use the direct
    column), so this is backward-compatible.
    """
    direct = f'Res: {field} confidence'
    if direct in columns:
        return direct
    for suffix in FACET_SUFFIXES:
        if field.endswith(suffix):
            parent = f'Res: {field[:-len(suffix)]} confidence'
            if parent in columns:
                return parent
    return None


def _fields_without_scores(columns, fields):
    """Fields from 'fields' that `get_metrics` cannot aggregate from 'columns'.

    `get_metrics` reads a field's counts unguarded: 'TP: ', 'FP: ' and 'FN: ' when a
    'TP: ' column exists for it, otherwise 'Cor: ', 'Mis: ' and 'Spu: '. A field lacking
    any column of its set has not been scored.
    """
    unscored = []
    for field in fields:
        prefixes = ('TP: ', 'FP: ', 'FN: ') if 'TP: ' + field in columns else ('Cor: ', 'Mis: ', 'Spu: ')
        if any(prefix + field not in columns for prefix in prefixes):
            unscored.append(field)
    return unscored


def get_metrics(res_df, fields):
    """ For results dataframe generated by validate
        produces dataframe with metrics for all available confidence levels and overall
    """
    metrics_list = []  # Accumulate rows as dictionaries instead of modifying DataFrame

    labeled_cases = len(res_df.index)
    
    # Handle case where 'Sys: exception' column doesn't exist
    if 'Sys: exception' in res_df.columns:
        exceptions_no = sum(res_df['Sys: exception'].notna())
        clean_df = res_df[res_df['Sys: exception'].isna()]
    else:
        exceptions_no = None
        clean_df = res_df

    # Append the first row for exceptions
    metrics_list.append({
        'field': 'exceptions',
        'confidence': None,
        'labeled cases': labeled_cases,
        'field-present cases': exceptions_no,
        'TP': None, 'TN': None, 'FP': None, 'FN': None,
        'precision (micro)': None, 'recall (micro)': None, 'F1 score (micro)': None, 'F2 score (micro)': None, 'accuracy': None, 'specificity': None,
        'cor': None, 'inc': None, 'mis': None, 'spu': None, 'par': None,
        'precision (macro)': None, 'recall (macro)': None, 'F1 score (macro)': None, 'F2 score (macro)': None
    })

    # Find all unique confidence levels across all fields
    all_confidence_levels = set()
    for field in fields:
        confidence_col = _confidence_column(field, clean_df.columns)
        if confidence_col:
            confidence_values = clean_df[confidence_col].dropna().unique()
            all_confidence_levels.update(confidence_values)

    # Convert to sorted list for consistent ordering
    confidence_levels = ['Overall'] + sorted(list(all_confidence_levels))

    for field in fields:
        confidence_field_name = _confidence_column(field, clean_df.columns)
        has_confidence = confidence_field_name is not None
        
        for confidence_level in confidence_levels:
            # Filter data based on confidence level
            if confidence_level == 'Overall':
                field_df = clean_df
            else:
                if not has_confidence:
                    continue  # Skip this confidence level if field doesn't have confidence data
                field_df = clean_df[clean_df[confidence_field_name] == confidence_level]
            
            if field_df.empty and confidence_level != 'Overall':
                continue  # Skip empty confidence groups

            labeled_cases = field_df[field].count()
            field_present_cases = field_df[field].apply(lambda x: not (is_scalar_empty(x) or is_no_finding(x))).sum()

            TP = TN = FP = FN = \
            cor = inc = mis = spu = par = \
            precision_micro = recall_micro = f1_score_micro = f2_score_micro = accuracy_micro = specificity_micro = \
            precision_macro = recall_macro = f1_score_macro = f2_score_macro = None

            # Check if binary columns exist for this field:
            if "TP: " + field in field_df.columns:

                # --- BINARY FIELD METRICS ---

                TP = field_df["TP: " + field].sum()
                TN = field_df["TN: " + field].sum() if 'TN: ' + field in field_df else None
                FP = field_df["FP: " + field].sum()
                FN = field_df["FN: " + field].sum()

                precision_micro, recall_micro, f1_score_micro, f2_score_micro, accuracy_micro, specificity_micro = calculate_binary_metrics(TP, FP, FN, TN)

                if 'Precision: ' + field in field_df:
                    precision_macro = field_df['Precision: ' + field].mean()
                    recall_macro = field_df['Recall: ' + field].mean()
                    f1_score_macro = field_df['F1 score: ' + field].mean()
                    f2_score_macro = field_df['F2 score: ' + field].mean()
            else:

                # --- NON-BINARY FIELD METRICS --

                cor = field_df['Cor: ' + field].sum()
                inc = field_df['Inc: ' + field].sum() if 'Inc: ' + field in field_df else None
                mis = field_df['Mis: ' + field].sum()
                spu = field_df['Spu: ' + field].sum()
                par = field_df['Par: ' + field].sum() if 'Par: ' + field in field_df else None
                TN = field_df['TN: ' + field].sum() if 'TN: ' + field in field_df else None

                if 'Precision: ' + field in field_df:
                    # if Precision present it means that it is a list field
                    precision_macro = field_df['Precision: ' + field].mean()
                    recall_macro = field_df['Recall: ' + field].mean()
                    f1_score_macro = field_df['F1 score: ' + field].mean()
                    f2_score_macro = field_df['F2 score: ' + field].mean()
                precision_micro, recall_micro, f1_score_micro, f2_score_micro, specificity_micro = calculate_metrics(
                    cor, par or 0, inc or 0, spu, mis, TN
                )

            # Append computed row as a dictionary
            metrics_list.append({
                'field': field,
                'confidence': confidence_level,
                'labeled cases': labeled_cases,
                'field-present cases': field_present_cases,
                "TP": TP,
                "TN": TN,
                "FP": FP,
                "FN": FN,
                'precision (micro)': precision_micro,
                'recall (micro)': recall_micro,
                'F1 score (micro)': f1_score_micro,
                'F2 score (micro)': f2_score_micro,
                'accuracy': accuracy_micro,
                'specificity': specificity_micro,
                'cor': cor,
                'inc': inc,
                'mis': mis,
                'spu': spu,
                'par': par,
                'precision (macro)': precision_macro,
                'recall (macro)': recall_macro,
                'F1 score (macro)': f1_score_macro,
                'F2 score (macro)': f2_score_macro
            })

    # Convert the list to a DataFrame at the end
    metrics = pd.DataFrame(metrics_list)

    # Drop confidence column if it only contains 'Overall' or NaN values
    if 'confidence' in metrics.columns and set(metrics['confidence'].dropna()) <= {'Overall'}: 
        metrics.drop('confidence', axis=1, inplace=True)

    metrics.dropna(axis=1, how="all", inplace=True)

    return metrics

def compare_results(expected, actual, hierarchy={}):
    """
    Compares expected results with actual results, ignoring duplicates.

    If the inputs are scalar values (int, float, string), the function checks for equality,
    considering case-insensitivity for strings.

    If the inputs are lists, the function computes lists of 'Correct', 'Missing', and 'Spurious' elements without considering duplicates:
    - 'Correct': List of unique elements that are present in both lists (considering case-insensitive for strings).
    - 'Incorrect': For scalar values: list containing actual value if expected not equals to actual; For lists: list of actual values that are children of expected
    - 'Missing': List of unique elements that are in the expected list but not in the actual list.
    - 'Spurious': List of unique elements that are in the actual list but not in the expected list.
    - 'Partial': List of unique elements from expected which parents are present in actual lists.

    strings will try to parse into float: "4" equals to 4

    Args:
    expected (int, float, str, list): The expected result.
    actual (int, float, str, list): The actual result.
    hierarchy : A flat dictionary where key is a child and value is a parent for partial match

    Returns:
    dict: A dictionary with keys 'Correct', 'Incorrect', 'Missing', 'Spurious', and 'Partial', mapping to their respective lists.

    How to distinguish empty results from not labeled results:
        SCALAR:
            if labeled value is empty then row was not labeled at all
            if label value is "-" then row was labeled as "No information"
            any other value means particular label value
        LISTS:
            empty - not labeled
            '-' OR [] - No information
            [item1, item2,..] - particular label values
        Labeled cases - number of rows with label
        Empty labels - number of rows marked as "No information"


        SCALAR
        label       result       Cor   Inc   Spu   Mis   Par
        a           a            [a]
        a           b                  [b]
        TNBC        BC                                   [BC]
        BC          TNBC               [TNBC]
        a                                          [a]
        -           a                        [a]
        -                        []    []    []    []    []
                    a            None  None  None  None  None

        LISTS
        label       result       Cor   Inc   Spu   Mis   Par
        [a]         [a]          [a]
        [a]         [b]                      [b]   [a]
        [TNBC]      [BC]                                 [BC]
        [BC]        [TNBC]             [TNBC]
        [a]         []                             [a]
        [] or -     [a]                      [a]
        [] or -     []           []    []    []    []    []
                    [a]          None  None  None  None  None
    """

    # Normalize keys/values the same way as expected/actual (float-parse then casefold),
    # so the hierarchy matches however the compared values were normalized and tolerates
    # non-string codes (e.g. numeric-coded enums) instead of raising on .casefold().
    hierarchy = {normalize(k): normalize(v) for k, v in hierarchy.items()}

    output = {'Correct': [], 'Incorrect': [], 'Missing': [], 'Spurious': [], 'Partial': []}

    if isinstance(expected, list) or isinstance(actual, list):
        if (is_expected_undefined(expected)):
            return {'Correct': None, 'Incorrect': None, 'Missing': None, 'Spurious': None, 'Partial': None}

        # Convert all elements to lowercase strings for case-insensitive comparison
        # and remove duplicates by converting to sets.
        expected_set = normalize_list(expected)
        expected_parents_set = {hierarchy[s] for s in expected_set if s in hierarchy}

        actual_set = normalize_list(actual)
        actual_parents_set = {hierarchy[s] for s in actual_set if s in hierarchy}

        output['Correct'] = list(expected_set & actual_set)  # matching exactly

        for missing in expected_set - actual_set - actual_parents_set:
            if missing in hierarchy and hierarchy[missing] in actual_set:
                output['Partial'].append(missing)  # actual set has parent value therefore Partial
            else:
                output['Missing'].append(missing)

        for spurious in actual_set - expected_set - expected_parents_set:
            if spurious in hierarchy and hierarchy[spurious] in expected_set:
                output['Incorrect'].append(spurious)  # expected set has parent value therefore Incorrect
            else:
                output['Spurious'].append(spurious)

    else: #both expected and actual are not lists

        expected = normalize(expected)
        actual = normalize(actual)

        if (is_expected_undefined(expected)):
            return {'Correct': None, 'Incorrect': None, 'Missing': None, 'Spurious': None, 'Partial': None}

        if is_scalar_empty(expected) and is_scalar_empty(actual):
            return output

        if expected == actual:
            output['Correct'] = [expected]
        elif is_scalar_empty(expected) and not is_scalar_empty(actual):
            output['Spurious'] = [actual]
        elif not is_scalar_empty(expected) and is_scalar_empty(actual):
            output['Missing'] = [expected]
        elif expected in hierarchy and hierarchy[expected] == actual:
            output['Partial'] = [expected]  # actual value is a parent of expected
        else:
            output['Incorrect'] = [actual]

    return output

def normalize(x):
    if isinstance(x, str):
        x = x.strip()  # Remove leading and trailing whitespace
        try:
            return float(x)
        except:
            return x.casefold()
    else:
        return x

def normalize_list(values):
    if isinstance(values, list):
        result = set(normalize(x) for x in values)
    else:
        if not is_scalar_empty(values):
            result = {normalize(values)}
        else:
            result = set()
    return result

def is_scalar_empty(value):
    """True when a scalar cell holds no value to compare — not labelled, or no finding.

    Deliberately covers both: several call sites below only care that there is nothing to
    match. Where the distinction matters (a cell that says nothing vs. one that asserts
    nothing was found), use `llmvalidate.cells.is_unlabelled` / `is_no_finding` instead.
    """
    return is_unlabelled(value) or value == NO_FINDING

def is_expected_undefined(value):
    """True when a label cell says nothing about its field (`None` / `""` / NaN).

    Such a row is out of scope for that field — neither numerator nor denominator — which
    is what makes partial labelling work. `"-"` is *not* undefined: it is a real label.
    """
    return is_unlabelled(value)

def _single_row_worker(row_tuple):
    """Runs in a separate process / thread.
       Accepts (i, row_dict, raw_text_column_name, callback) because
       top‑level, pickle‑friendly functions are required for ProcessPools.
    """
    i, row_in, raw_text_column_name, callback = row_tuple
    row_out   = {}                # what we will send back

    # local per‑worker cache – fast, zero IPC cost
    if "_CACHE" not in _single_row_worker.__dict__:
        _single_row_worker._CACHE = {}
    cache = _single_row_worker._CACHE

    row_start_time = time.time()  # Start the timer for each row
    try:
        cache_key = row_in[raw_text_column_name]
        cache_key = "" if pd.isna(cache_key) else str(cache_key).strip(string.whitespace + string.punctuation).lower()

        # Check if result is already cached
        if cache_key in cache:
            from_cache = True
            res, tokens_usage = cache[cache_key]
        else:
            res, tokens_usage = callback(row_in, i, raw_text_column_name)  # structure information
            from_cache = False
            cache[cache_key] = (res, {})  # Store result in cache

        # Iterate over the key-value pairs in the result dictionary
        for key, value in res.items():
            # Create a new column in the DataFrame using the key
            # Assign the corresponding value to the column
            row_out['Res: ' + key] = value

        row_out['Sys: from cache'] = from_cache

        # Iterate over the key-value pairs in the tokens dictionary
        for token_key, token_value in tokens_usage.items():
            # Assign the corresponding value to the column
            row_out['Sys: ' + token_key] = token_value


        row_out["Sys: exception"]  = np.nan          # keep column dtype homogeneous

    except Exception as e:
        row_out['Sys: exception'] = e

    # Calculate the time taken to process the row
    row_end_time = time.time()  # End the timer for each row
    row_elapsed_time = row_end_time - row_start_time
    # Assign the time taken to a new column in the DataFrame
    row_out['Sys: time taken'] = row_elapsed_time

    row_out["_orig_index"]     = i                  # re‑index later
    return row_out

def _reorder_result_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Column order:
      1. Columns that don't belong to any base group
      2. For each label base (a column that has a matching 'Res: {base}') in original order:
           All columns starting with that base name, then Res:, confidence, justification, metrics
      3. Remaining Res: columns (rare edge cases)
      4. System columns (Sys:)
      5. Any stragglers (safety)
    Metrics auto-detected (binary vs non-binary).
    """
    if df.empty:
        return df

    cols = list(df.columns)

    # Label base columns: those with a corresponding Res: column
    label_bases = [c for c in cols if f'Res: {c}' in cols]

    system_cols = [c for c in cols if c.startswith('Sys: ')]
    res_cols_all = [c for c in cols if c.startswith('Res: ')]

    metric_prefixes_binary_counts = ["TP: ", "FP: ", "FN: ", "TN: "]
    metric_prefixes_non_binary_counts = ["Cor: ", "Inc: ", "Mis: ", "Spu: ", "Par: ", "TN: "]
    metric_prefixes = ["Precision: ", "Recall: ", "Accuracy: ", "F1 score: ", "F2 score: ", "Specificity: "]

    metric_prefixes_all = metric_prefixes_binary_counts + metric_prefixes_non_binary_counts + metric_prefixes

    # Identify metric columns so they are not treated as original non-label columns
    metric_cols = {c for c in cols if any(c.startswith(p) for p in metric_prefixes_all)}

    used = set()
    new_order = []

    # Helper function to find columns that start with a base name
    def find_columns_starting_with_base(base_name):
        """Find all columns that start with the base name (but are not the base itself or Res:/Sys:/metric columns)"""
        related_cols = []
        for c in cols:
            if c == base_name:
                continue
            if c.startswith('Res: ') or c.startswith('Sys: '):
                continue
            if c in metric_cols:
                continue
            if c.startswith(base_name):
                related_cols.append(c)
        return related_cols

    # 1. Columns that don't belong to any base group
    for c in cols:
        if c in label_bases:
            continue
        if c.startswith('Res: ') or c.startswith('Sys: '):
            continue
        if c in metric_cols:
            continue
        
        # Check if this column belongs to any base group
        belongs_to_base = False
        for base in label_bases:
            if c.startswith(base) and c != base:
                belongs_to_base = True
                break
        
        if not belongs_to_base:
            new_order.append(c)
            used.add(c)

    # 2. Grouped label sections with all related columns
    for base in label_bases:
        # First add all columns that start with this base name (excluding the base itself and special columns)
        related_cols = find_columns_starting_with_base(base)
        for related_col in related_cols:
            if related_col not in used:
                new_order.append(related_col)
                used.add(related_col)

        # Then add the base column itself
        if base not in used:
            new_order.append(base)
            used.add(base)

        # Then add Res: column
        core_col = f'Res: {base}'
        if core_col in cols and core_col not in used:
            new_order.append(core_col)
            used.add(core_col)

        # confidence / justification
        conf_col = f'Res: {base} confidence'
        just_col = f'Res: {base} justification'
        if conf_col in cols and conf_col not in used:
            new_order.append(conf_col)
            used.add(conf_col)
        if just_col in cols and just_col not in used:
            new_order.append(just_col)
            used.add(just_col)

        # Metrics (binary first else non-binary set)
        if (f'TP: {base}') in cols:  # binary metrics
            for p in (metric_prefixes_binary_counts + metric_prefixes):
                mc = p + base
                if mc in cols and mc not in used:
                    new_order.append(mc)
                    used.add(mc)
        else:
            if any((p + base) in cols for p in metric_prefixes_non_binary_counts):
                for p in metric_prefixes_non_binary_counts:
                    mc = p + base
                    if mc in cols and mc not in used:
                        new_order.append(mc)
                        used.add(mc)

            if any((p + base + ' items') in cols for p in metric_prefixes_non_binary_counts):
                for p in metric_prefixes_non_binary_counts:
                    mc = p + base + ' items'
                    if mc in cols and mc not in used:
                        new_order.append(mc)
                        used.add(mc)

            if any((p + base) in cols for p in metric_prefixes):
                for p in metric_prefixes:
                    mc = p + base
                    if mc in cols and mc not in used:
                        new_order.append(mc)
                        used.add(mc)

    # 3. Remaining Res: columns
    for c in res_cols_all:
        if c not in used:
            new_order.append(c)
            used.add(c)

    # 4. System columns
    for c in system_cols:
        if c not in used:
            new_order.append(c)
            used.add(c)

    # 5. Stragglers (safety)
    for c in cols:
        if c not in used:
            new_order.append(c)
            used.add(c)

    return df[new_order]

def process_all(df: pd.DataFrame,
                callback,
                raw_text_column_name: str = "raw_text",
                max_workers: int | None    = 1,
                use_threads: bool          = True):
    """ For each case from df calls 'callback' function and adds results
        Input
            'df' - pandas dataframe with input and labeled data
            'callback' - function which does structuring, receives two parameters:
                            row - row from 'df' with case data
                            i - index of the row

        Returns pandas data frame same as df but with added columns:
            'Res: + result_name'
            'Sys: exception' - exception information if there was an exception
            'Sys: time taken' - time taken in seconds

        Parallel version of ``process_all`` using the concurrent.futures API.
        ``use_threads=False`` → processes       (best for CPU work)  
        ``use_threads=True``  → ThreadPoolExec (best for I/O work)

        To enable parallelism set max_workers = None

        If use_threads = False dont forget to wrap outer code in 
            if __name__ == "__main__":  
                main()
    """

    # prepare data once to avoid pickling the whole DataFrame for every task
    tasks = [(i, row, raw_text_column_name, callback) for i, row in df.iterrows()]

    Executor = cf.ThreadPoolExecutor if use_threads else cf.ProcessPoolExecutor
    max_workers = max_workers or os.cpu_count()

    # On a ThreadPoolExecutor this will clear the shared in-process cache for all threads.
    # On a ProcessPoolExecutor, each child process starts with a fresh copy of the module (i.e. an empty cache) anyway
    _single_row_worker._CACHE = {} #reset cache

    results = []
    with Executor(max_workers=max_workers) as pool:
        # tqdm + as_completed gives a responsive progress bar
        for f in tqdm(cf.as_completed([pool.submit(_single_row_worker, t) for t in tasks]),
                      total=len(tasks),
                      desc="Processing rows"):
            results.append(f.result())

    # Re‑assemble – much faster than repeatedly appending rows
    res_df = pd.DataFrame(results).set_index("_orig_index")
    res_df = df.join(res_df, how="left")            # preserve original cols & order

    # Reorder for readability (no metrics yet)
    res_df = _reorder_result_columns(res_df)

    return res_df


def validate(source_df, fields, structure_callback, output_folder=None, drop_columns=[], 
             file_prefix = datetime.now().strftime("%Y-%m-%d %H-%M-%S"),
             raw_text_column_name = 'raw_text',
             comparison_callback = None,
             max_workers: int | None = 1,
             use_threads: bool = True,
             hierarchy = {},
             derived_fields = ()):
    """
    Performs validation by applying a structuring callback to an input dataset and evaluating performance.

    This function processes the given CSV file, applies the provided structuring logic, and compares the generated
    results against the provided labels. It returns the resulting DataFrames and generates two CSV files in the 
    specified output folder, each prefixed with the current timestamp:

    1. **results.csv**: Detailed case-by-case comparison of the generated values and the corresponding labels.
    2. **metrics.csv**: Aggregated performance metrics across all cases, broken down by each specified field.

    ### Parameters:
    - **source_df (Data Frame)**: 
        Dataframe with raw texts and labels. Must have unique index 'Case No'.
    
    - **fields (list of str, optional)**: 
        List of column names representing the label fields to be evaluated.
        If None and structure_callback is also None, fields will be automatically inferred 
        from columns that have corresponding "Res: " columns.

    - **derived_fields (collection of str, optional)**:
        Names in ``fields`` that the ``comparison_callback`` **creates** during scoring, so
        they are exempt from the "must already be a column in source_df" check. Default
        ``()`` (no derived fields) keeps the current behavior: every scored field must be an
        input column.

        This splits a distinction ``fields`` otherwise conflates: a name in ``fields`` is
        both *the column holding the labels* and *the name of the thing being scored*. Those
        usually coincide, but need not — a ``comparison_callback`` can derive what it scores
        from a different column (e.g. score a ``spans`` field computed from a ``labels``
        column) and write the field plus its own ``TP:``/``FP:``/``FN:`` counts onto the row.
        For such a field only the second meaning applies and there is no input column to
        require, which is what ``derived_fields`` declares. The check is kept for every other
        field because it is what catches a misspelled field name.

        Rules, each failing fast with a clear message:
        - a name in ``derived_fields`` that is not in ``fields`` is a ``ValueError`` — it
          exempts nothing and is usually a typo;
        - a non-empty ``derived_fields`` with ``comparison_callback=None`` is a
          ``ValueError`` — nothing would create the column;
        - a bare string (``derived_fields='spans'``) is a ``TypeError``, rather than a silent
          iteration over its characters;
        - a derived field that *is* present in ``source_df`` anyway is accepted with no error
          and no warning, so datasets carrying placeholder columns keep working unchanged;
        - a derived field still missing after scoring is a ``ValueError`` naming it, instead
          of a bare ``KeyError`` raised later from inside ``get_metrics``.

    - **structure_callback (callable, optional)**: 
        A callback function that will be applied to each row to generate structured predictions.
        If None, assumes that source_df already contains "Res: " columns with results.

    - **comparison_callback (callable, optional)**:
        A callback function that will be applied to each row to generate comparison results.
        It receives the row after the built-in scoring and may score a field itself by
        writing that field's ``TP:``/``FP:``/``FN:`` (or ``Cor:``/``Mis:``/``Spu:``) counts
        onto the row.

    - **hierarchy (dict, optional)**:
        A PER-FIELD nested map ``{field: {child: parent}}`` enabling partial (hierarchical)
        matching. Default ``{}`` means no partial matching (current behavior). For a given
        field, when a prediction equals the *parent* of the labeled child (i.e. the prediction
        is less specific than the truth), it scores as a **Partial** match worth 0.5 in both
        precision and recall — ``(cor + 0.5*par)/denom`` — instead of Incorrect. Two semantic
        properties: (1) only DIRECT parent matches (one level) count — a grandparent does not;
        (2) credit is asymmetric — it is granted only when the prediction is the parent of the
        label, not when the prediction is more specific (a child) than the label.

    - **output_folder (str, optional)**:
        Directory where the output CSV files will be saved. 
        If not provided, results will only be returned as DataFrames.

    - **drop_columns (list of str, optional)**: 
        List of columns to exclude from the output dataset. 
        For example, this can be used to omit raw text fields for privacy or file size reduction.
        Or to remove irrelevant output fields (they will have 'Res: prefix')

    ### Returns:
    - **tuple (pd.DataFrame, pd.DataFrame)**: 
        A pair of DataFrames corresponding to:
        - The **results** DataFrame with row-level details.
        - The **metrics** DataFrame with aggregated performance statistics.

    ### Raises:
    - **ValueError** when a scored field cannot be scored, naming every such field instead
      of a bare ``KeyError`` raised later from inside ``get_metrics``. A field is scored
      either by the built-in comparison, which needs its ``Res: <field>`` column, or by the
      ``comparison_callback`` writing its counts. So:
        - with ``comparison_callback=None``, every field must have a ``Res: <field>`` column
          once the structuring pass is done: ``structure_callback`` must return a key named
          exactly as the field for at least one row, and the column must not be listed in
          ``drop_columns``. This is reported before the comparison runs;
        - with a ``comparison_callback``, a field with no ``Res: <field>`` column is accepted
          as long as the callback writes its counts, so this is reported after the
          comparison, for the fields that still have none.
      A field whose result is returned for some rows only has a ``Res: <field>`` column and
      is scored: the rows without a result count as an empty prediction.
    - **ValueError** / **TypeError** for the input mistakes described under the parameters
      above (duplicate index values, missing label or result columns, ``derived_fields``
      misuse).

    ### Notes:
    - The output CSV files are saved with filenames prefixed by the current timestamp to avoid overwriting previous runs.
    - The source df should have index with unique values for proper processing.
    """

    if source_df.index.has_duplicates:
        raise ValueError("Please remove duplicate values in index column")

    # derived_fields is a collection of field names, so a bare string is a caller mistake:
    # it would iterate into single characters ('spans' -> 's', 'p', 'a', ...) and silently
    # exempt names nobody declared. Fail fast with a clear message, the same way the
    # hierarchy shape is checked in compare_results_all.
    if isinstance(derived_fields, (str, bytes)):
        raise TypeError(
            "derived_fields must be a collection of field names, not a single string; "
            f"pass ({derived_fields!r},) to declare one derived field"
        )
    derived_fields = tuple(derived_fields)

    # Infer fields from columns if both structure_callback and fields are None
    if structure_callback is None and fields is None:
        inferred_fields = infer_fields(source_df)
        
        if not inferred_fields:
            raise ValueError("Cannot infer fields: no columns found with both base field and corresponding 'Res: ' columns")
        
        fields = inferred_fields

    # Validate that fields parameter is provided when structure_callback is not None
    if structure_callback is not None and fields is None:
        raise ValueError("fields parameter is required when structure_callback is provided")

    # A derived field is one of the scored fields, so a name outside 'fields' exempts
    # nothing — that is a caller mistake (typically a typo), not a feature.
    unknown_derived_fields = [field for field in derived_fields if field not in fields]
    if unknown_derived_fields:
        raise ValueError(
            f"The following derived_fields are not in fields: {unknown_derived_fields}. "
            "derived_fields must be a subset of fields (they are scored fields whose column "
            "the comparison_callback creates)"
        )

    # A derived field exists only because the comparison_callback writes it, so without a
    # callback nothing would ever create the column.
    if derived_fields and comparison_callback is None:
        raise ValueError(
            f"derived_fields {list(derived_fields)} require a comparison_callback to create "
            "them; with comparison_callback=None nothing adds those columns"
        )

    # Validate that all specified fields exist in source_df. Derived fields are exempt: the
    # comparison_callback creates them during scoring, so there is no input column to find
    # (compare_results_all already tolerates a scored field that is not yet a column).
    missing_fields = [field for field in fields
                      if field not in source_df.columns and field not in derived_fields]
    if missing_fields:
        raise ValueError(f"The following fields are missing from source_df: {missing_fields}")

    # If structure_callback is None, validate that corresponding "Res: " columns exist
    if structure_callback is None:
        missing_res_columns = [f"Res: {field}" for field in fields if f"Res: {field}" not in source_df.columns]
        if missing_res_columns:
            raise ValueError(f"When structure_callback is None, the following result columns must be present in source_df: {missing_res_columns}")

    if output_folder:
        os.makedirs(output_folder, exist_ok=True)

    source_df = convert_lists(source_df)  #it reads lists and strings from csv, so we need to parse them and make lists

    if structure_callback is not None:
        ###################################
        # Get function result for each row and save into new DataFrame
        res_df = process_all(source_df, structure_callback, raw_text_column_name, max_workers, use_threads)
    else:
        # Use source_df as res_df when structure_callback is None (results already present)
        res_df = source_df.copy()

    res_df = convert_lists(res_df) 
    res_df.drop(columns=drop_columns, inplace=True)

    # Save results
    if output_folder:
        res_df.to_csv(os.path.join(output_folder, f"{file_prefix} results.csv"))

    # Without a comparison_callback the built-in comparison is the only thing that scores a
    # field, and it skips a field that has no 'Res: ' column. Such a field is already known
    # here to end up without counts, so report it before the comparison runs. The results
    # saved just above stay on disk to show what the structuring pass did return.
    if comparison_callback is None:
        fields_without_result = [
            field for field in _fields_without_scores(res_df.columns, fields)
            if field not in res_df.columns or 'Res: ' + field not in res_df.columns
        ]
        if fields_without_result:
            raise ValueError(
                f"The following fields have no result column to score: {fields_without_result}. "
                "Each scored field needs a 'Res: <field>' column: structure_callback must "
                "return a key named exactly as the field for at least one row (if every row "
                "failed, see the 'Sys: exception' column) and the column must not be listed "
                "in drop_columns. Otherwise remove the field from fields, or score it in a "
                "comparison_callback"
            )

    ###################################
    # Analyse the results and calculate the metrics
    res_df = compare_results_all(res_df, fields, hierarchy=hierarchy, comparison_callback=comparison_callback, raw_text_column_name=raw_text_column_name)

    # Scoring is done, so a declared derived field must exist by now. Report it here:
    # get_metrics reads field_df[field] unguarded, so an undelivered derived field would
    # otherwise surface as a bare `KeyError: '<field>'` from deep inside it.
    undelivered_derived_fields = [field for field in derived_fields if field not in res_df.columns]
    if undelivered_derived_fields:
        raise ValueError(
            f"The following derived_fields are still missing after comparison: "
            f"{undelivered_derived_fields}. They were exempted from the source_df column "
            "check because comparison_callback was expected to create them during scoring"
        )

    # A comparison_callback may score a field itself, so a field with no 'Res: ' column is
    # only known to be unscored once the callback has run on every row. Report it here:
    # get_metrics reads the counts unguarded, so an unscored field would otherwise surface
    # as a bare `KeyError: 'Cor: <field>'` from deep inside it.
    if not res_df.empty:
        unscored_fields = _fields_without_scores(res_df.columns, fields)
        if unscored_fields:
            raise ValueError(
                f"The following fields were not scored: {unscored_fields}. A field is scored "
                "from its 'Res: <field>' column, which structure_callback creates by "
                "returning a key named exactly as the field, or by a comparison_callback "
                "that writes its 'TP: '/'FP: '/'FN: ' (or 'Cor: '/'Mis: '/'Spu: ') counts "
                "onto the row. Provide one of the two, or remove the field from fields"
            )

    # Save results
    if output_folder:
        res_df.to_csv(os.path.join(output_folder, f"{file_prefix} results.csv"))

    ###################################
    # Calculate and display metrics for each field
    metrics_df = get_metrics(res_df, fields)

    # Save metrics
    if output_folder:
        metrics_df.to_csv(os.path.join(output_folder, f"{file_prefix} metrics.csv"), index=False)

    return res_df, metrics_df


def bootstrap_CI(
    res_df: pd.DataFrame,
    fields,
    n_bootstrap: int = 5000,
    ci: float = 0.95,
    random_state: int | None = 42
) -> pd.DataFrame:
    """
    Calculate bootstrap confidence intervals for validation metrics.
    
    This function performs bootstrap resampling to estimate confidence intervals
    for validation metrics across specified fields. For each bootstrap iteration,
    it samples with replacement from the input dataframe, calculates metrics,
    and then aggregates all bootstrap samples to compute confidence intervals.
    
    Parameters:
    -----------
    res_df : pd.DataFrame
        Results dataframe containing validation results with comparison columns
        (e.g., 'Cor: field', 'Inc: field', etc.) generated by validate.
        
    fields : list of str
        List of field names for which to calculate confidence intervals.
        These should correspond to columns in res_df.
        
    n_bootstrap : int, default=5000
        Number of bootstrap iterations to perform. Higher values provide
        more stable confidence intervals but take longer to compute.
        
    ci : float, default=0.95
        Confidence interval level (between 0 and 1). Default is 0.95 for
        95% confidence intervals.
        
    random_state : int or None, default=42
        Random seed for reproducible bootstrap sampling. Set to None for
        non-deterministic results.
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with confidence intervals for each metric and field combination.
        Columns include:
        - 'field': Field name
        - '{metric}: mean': Bootstrap mean for each metric
        - '{metric}: lower': Lower bound of confidence interval
        - '{metric}: upper': Upper bound of confidence interval
        
    Raises:
    -------
    ValueError
        - If ci is not between 0 and 1
        - If res_df has fewer than 2 rows
        - If any specified fields contain missing labels (NaN values)
    """
    if not (0 < ci < 1):
        raise ValueError("ci must be in (0, 1)")

    n = len(res_df)
    if n < 2:
        raise ValueError("Need at least 2 rows in res_df for bootstrap.")

    if not fields:
        fields = infer_fields(res_df)

    # Validate that there are no missing labels (NaN) in specified fields
    missing_fields = [field for field in fields if res_df[field].isna().any()]
    if missing_fields:
        raise ValueError(f"Missing labels (NaN) found in the following fields: {missing_fields}")

    rng = np.random.default_rng(random_state)
    alpha = 1.0 - ci
    q_lo = 100 * (alpha / 2.0)
    q_hi = 100 * (1.0 - alpha / 2.0)

    # Collect all sample_metrics_df in a list
    all_metrics = []
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        sample_df = res_df.iloc[idx]
        sample_metrics_df = get_metrics(sample_df, fields)
        all_metrics.append(sample_metrics_df)

    # Concatenate all sample_metrics_df vertically
    combined_df = pd.concat(all_metrics, ignore_index=True)

    # For each unique field, calculate CI for each other column (excluding 'field')
    result_rows = []
    metric = [col for col in combined_df.columns if col not in ('field')]

    # Preserve the order of fields as they appear in combined_df
    seen_fields = set()
    ordered_fields = []
    for field in combined_df['field']:
        if field not in seen_fields:
            ordered_fields.append(field)
            seen_fields.add(field)

    for field in ordered_fields:
        field_df = combined_df[combined_df['field'] == field]
        row = {'field': field}
        for col in metric:
            arr = field_df[col].dropna().values.astype(float)
            if arr.size == 0:
                continue

            if col == 'labeled cases':
                row[f'labeled cases'] = float(np.mean(arr)) #all cases are labeled for all fields
            else:
                row[f'{col}: mean'] = float(np.mean(arr))
                row[f'{col}: lower'] = float(np.percentile(arr, q_lo))
                row[f'{col}: upper'] = float(np.percentile(arr, q_hi))
        result_rows.append(row)

    # Add a row at the end with N and CI information
    result_rows.append({'field': f'N={n_bootstrap}; CI={int(ci*100)}%'})

    out_df = pd.DataFrame(result_rows).reset_index(drop=True)
    return out_df