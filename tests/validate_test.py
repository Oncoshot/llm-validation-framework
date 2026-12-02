import pandas as pd
import pytest
import llmvalidate.validation as v
from llmvalidate.utils import convert_lists
from llmvalidate.structured import StructuredResult, StructuredField, StructuredGroup
from llmvalidate.utils import flatten_structured_result


pd.options.display.width = 0

_CASES = [
    { 
        "labels": {
            "flag": True,
            "fruits": ["apple", "banana"],
            "color": "red", 
            "orphan": "x",
            "raw_text": "case 0",
        }, 
        "structured_result": StructuredResult(
            groups= [
                StructuredGroup(
                    group_name="group1",
                    fields=[
                        StructuredField(name="flag", value=True, justification="", confidence=""),
                        StructuredField(name="fruits", value=["apple", "cherry"], justification="", confidence="High"),
                    ],
                ),
                StructuredGroup(
                    group_name="group two",
                    fields=[
                        StructuredField(name="color", value="Red", justification="", confidence="High"),
                    ],
                ),
            ],
        )},
    {
        "labels": {
            "flag": True,
            "fruits": ["Apple"],
            "color": "blue",
            "orphan": "y",
            "raw_text": "case 1",
        },
        "structured_result": StructuredResult(
            groups= [
            StructuredGroup(
                group_name="group1",
                fields=[
                    StructuredField(name="flag", value=False, justification="", confidence=""),
                    StructuredField(name="fruits", value=["apple", "banana"], justification="", confidence="Low"),
                ],
            ),
            StructuredGroup(
                group_name="group two",
                fields=[
                    StructuredField(name="color", value="green", justification="", confidence="Low"),
                ],
            ),
        ]),
    },
    {
        "labels": {
            "flag": False,
            "fruits": "-",
            "color": "-",
            "orphan": "z",
            "raw_text": "case 2",
        },
        "structured_result": StructuredResult(
            groups= [
            StructuredGroup(
                group_name="group1",
                fields=[
                    StructuredField(name="flag", value=True, justification="", confidence=""),
                    StructuredField(name="fruits", value=[], justification="", confidence="High"),
                ],
            ),
            StructuredGroup(
                group_name="group two",
                fields=[
                    StructuredField(name="color", value="yellow", justification="", confidence="-"),
                ],
            ),
        ]),
    },
    {
        "labels": {
            "flag": False,
            "fruits": ["cherry"],
            "color": "green",
            "orphan": "w",
            "raw_text": "case 3",
        },
        "structured_result": StructuredResult(
            groups= [
            StructuredGroup(
                group_name="group1",
                fields=[
                    StructuredField(name="flag", value=False, justification="", confidence=""),
                    StructuredField(name="fruits", value=["cherry"], justification="", confidence=None),
                ],
            ),
            StructuredGroup(
                group_name="group two",
                fields=[
                    StructuredField(name="color", value="-", justification="", confidence="High"),
                ],
            ),
        ]),
    },
    {
        "labels": {
            "flag": True,
            "fruits": [],
            "color": "-",
            "orphan": "-",
            "raw_text": "case 4",
        },
        "structured_result": StructuredResult(
            groups= [
            StructuredGroup(
                group_name="group1",
                fields=[
                    StructuredField(name="flag", value=False, justification="", confidence=""),
                    StructuredField(name="fruits", value=["apple"], justification="", confidence="NA"),
                ],
            ),
            StructuredGroup(
                group_name="group two",
                fields=[
                    StructuredField(name="color", value="", justification="", confidence=""),
                ],
            ),
        ]),
    },
    {
        "labels": {
            "flag": False,
            "fruits": ["apple"],
            "color": "-",
            "orphan": "",
            "raw_text": "case 5",
        },
        "structured_result": StructuredResult(
            groups= [
            StructuredGroup(
                group_name="group1",
                fields=[
                    StructuredField(name="flag", value=False, justification="", confidence=""),
                    StructuredField(name="fruits", value="-", justification="", confidence="Low"),
                ],
            ),
            StructuredGroup(
                group_name="group two",
                fields=[
                    StructuredField(name="color", value="-", justification="", confidence="High"),
                ],
            ),
        ]),
    },
    {
        "labels": {
            "flag": True,
            "fruits": ["apple", "banana"],
            "color": "4",
            "orphan": None,
            "raw_text": "case 6",
        },
        "structured_result": StructuredResult(
            groups= [
            StructuredGroup(
                group_name="group1",
                fields=[
                    StructuredField(name="flag", value=True, justification="", confidence=""),
                    StructuredField(name="fruits", value=["banana"], justification="", confidence="High"),
                ],
            ),
            StructuredGroup(
                group_name="group two",
                fields=[
                    StructuredField(name="color", value=4, justification="", confidence="Low"),
                ],
            ),
        ]),
    },
    {
        "labels": {
            "flag": True,
            "fruits": None,
            "color": None,
            "orphan": None,
            "raw_text": "case 7",
        },
        "structured_result": StructuredResult(
            groups= [
            StructuredGroup(
                group_name="group1",
                fields=[
                    StructuredField(name="flag", value=False, justification="", confidence=""),
                    StructuredField(name="fruits", value=["apple"], justification="", confidence="High"),
                ],
            ),
            StructuredGroup(
                group_name="group two",
                fields=[
                    StructuredField(name="color", value="red", justification="", confidence="High"),
                ],
            ),
        ]),
    },
]

def _structure_callback(row, i, raw_text_column_name):
    """
    Return the pre-built StructuredResult (list[StructuredGroup]) for case i.
    """
    res = _CASES[i]["structured_result"]
    tokens = {}

    res = flatten_structured_result(res)

    return res, {}

def _metric(metrics_df, field, name, confidence_level='Overall'):
    """Helper function to get metric value for a specific field and confidence level"""
    return metrics_df.loc[(metrics_df.field == field) & (metrics_df.confidence == confidence_level), name].iloc[0]

def test_validate_basic_no_confidence():
    source_df = pd.DataFrame([c["labels"] for c in _CASES])

    res_df, metrics_df = v.validate(
        source_df=source_df,
        fields=['flag', 'fruits', 'color'],
        structure_callback=_structure_callback,
        output_folder=None,
        raw_text_column_name='raw_text'
    )

    # --- Column order validation ---
    expected_columns = [
        # original non-label columns
        'orphan', 'raw_text',
        # flag group (binary)
        'flag', 'Res: flag', 'Res: flag confidence', 'Res: flag justification',
        'TP: flag', 'FP: flag', 'FN: flag', 'TN: flag',
        # fruits group (non-binary)
        'fruits', 'Res: fruits', 'Res: fruits confidence', 'Res: fruits justification',
        'Cor: fruits', 'Mis: fruits', 'Spu: fruits',
        'Cor: fruits items', 'Mis: fruits items', 'Spu: fruits items',
        'Precision: fruits', 'Recall: fruits', 'F1 score: fruits', 'F2 score: fruits',
        # color group (non-binary)
        'color', 'Res: color', 'Res: color confidence', 'Res: color justification',
        'Cor: color', 'Inc: color', 'Mis: color', 'Spu: color', 'TN: color',
        'Cor: color items', 'Inc: color items', 'Mis: color items', 'Spu: color items',
        # system columns
        'Sys: from cache', 'Sys: exception', 'Sys: time taken'
    ]
    assert list(res_df.columns) == expected_columns

    # --- Spot check result dataframe ---
    assert res_df.loc[0, 'TP: flag'] == 1
    assert res_df.loc[1, 'FN: flag'] == 1
    assert res_df.loc[2, 'FP: flag'] == 1
    assert res_df.loc[3, 'TN: flag'] == 1

    assert res_df.loc[0, 'Cor: fruits'] == 1
    assert res_df.loc[0, 'Mis: fruits'] == 1
    assert res_df.loc[0, 'Spu: fruits'] == 1
    assert res_df.loc[0, 'Precision: fruits'] == pytest.approx(0.5)

    assert res_df.loc[0, 'Cor: color'] == 1
    assert res_df.loc[1, 'Inc: color'] == 1
    assert res_df.loc[2, 'Spu: color'] == 1
    assert res_df.loc[3, 'Mis: color'] == 1

    # --- Per-case TN for the scalar field ---
    # TN = 1 only when the label is '-' (no information) AND the prediction is empty
    assert res_df.loc[4, 'TN: color'] == 1   # label '-', prediction ''
    assert res_df.loc[5, 'TN: color'] == 1   # label '-', prediction '-'
    for i in [0, 1, 2, 3, 6]:                # labeled cases with label or prediction present
        assert res_df.loc[i, 'TN: color'] == 0
    assert pd.isna(res_df.loc[7, 'TN: color'])  # not labeled -> TN undefined
    # TN is not defined for list fields
    assert 'TN: fruits' not in res_df.columns

    # --- Verify that confidence column is present in metrics ---
    assert 'confidence' in metrics_df.columns

    # --- Metrics checks for Overall confidence level ---
    assert _metric(metrics_df, 'flag', 'labeled cases') == 8
    assert _metric(metrics_df, 'flag', 'field-present cases') == 8
    assert _metric(metrics_df, 'flag', 'TP') == 2
    assert _metric(metrics_df, 'flag', 'FP') == 1
    assert _metric(metrics_df, 'flag', 'FN') == 3
    assert _metric(metrics_df, 'flag', 'TN') == 2
    assert _metric(metrics_df, 'flag', 'precision (micro)') == pytest.approx(2/3)
    assert _metric(metrics_df, 'flag', 'recall (micro)') == pytest.approx(2/5)
    assert _metric(metrics_df, 'flag', 'F1 score (micro)') == pytest.approx(0.5)
    assert _metric(metrics_df, 'flag', 'accuracy') == pytest.approx(0.5)

    assert _metric(metrics_df, 'fruits', 'labeled cases') == 7
    assert _metric(metrics_df, 'fruits', 'field-present cases') == 5
    assert _metric(metrics_df, 'fruits', 'cor') == 4
    assert _metric(metrics_df, 'fruits', 'mis') == 3
    assert _metric(metrics_df, 'fruits', 'spu') == 3
    assert _metric(metrics_df, 'fruits', 'precision (micro)') == pytest.approx(4/7)
    assert _metric(metrics_df, 'fruits', 'recall (micro)') == pytest.approx(4/7)
    assert _metric(metrics_df, 'fruits', 'F1 score (micro)') == pytest.approx(4/7)

    assert _metric(metrics_df, 'color', 'labeled cases') == 7
    assert _metric(metrics_df, 'color', 'field-present cases') == 4
    assert _metric(metrics_df, 'color', 'cor') == 2
    assert _metric(metrics_df, 'color', 'inc') == 1
    assert _metric(metrics_df, 'color', 'mis') == 1
    assert _metric(metrics_df, 'color', 'spu') == 1
    assert _metric(metrics_df, 'color', 'precision (micro)') == pytest.approx(0.5)
    assert _metric(metrics_df, 'color', 'recall (micro)') == pytest.approx(0.5)
    assert _metric(metrics_df, 'color', 'F1 score (micro)') == pytest.approx(0.5)

    # --- Aggregated TN for the scalar field ---
    # cases 4 and 5 (label '-', prediction empty) -> TN = 2 = sum of the per-case column,
    # and specificity uses exactly this TN: TN / (TN + spu) = 2 / 3
    assert _metric(metrics_df, 'color', 'TN') == 2
    assert _metric(metrics_df, 'color', 'TN') == res_df['TN: color'].sum()
    assert _metric(metrics_df, 'color', 'specificity') == pytest.approx(2/3)
    # TN stays undefined for list fields
    assert pd.isna(_metric(metrics_df, 'fruits', 'TN'))

    assert metrics_df.loc[metrics_df.field == 'exceptions', 'field-present cases'].iloc[0] == 0

def test_process_all_with_cases():
    """
    Verifies process_all independently:
    - Flattens structured_result into 'Res:' columns
    - Creates confidence/justification columns only when confidence is not None
    - Preserves list / scalar / numeric types
    - No caching triggered (unique raw_text per row)
    - No exceptions raised
    - Missing confidence (None) results in NaN for that row
    - Column ordering groups label + result + confidence + justification
    """
    source_df = pd.DataFrame([c["labels"] for c in _CASES])

    res_df = v.process_all(
        source_df,
        _structure_callback,
        raw_text_column_name='raw_text',
        max_workers=1,
        use_threads=True
    )

    # --- Column order validation (process_all has no metrics yet) ---
    expected_columns = [
        'orphan', 'raw_text',
        'flag', 'Res: flag', 'Res: flag confidence', 'Res: flag justification',
        'fruits', 'Res: fruits', 'Res: fruits confidence', 'Res: fruits justification',
        'color', 'Res: color', 'Res: color confidence', 'Res: color justification',
        'Sys: from cache', 'Sys: exception', 'Sys: time taken'
    ]
    assert list(res_df.columns) == expected_columns

    # Basic shape
    assert len(res_df) == len(_CASES)

    # Columns existence
    for base in ['flag', 'fruits', 'color']:
        assert f"Res: {base}" in res_df.columns

    # Confidence columns
    assert "Res: flag confidence" in res_df.columns
    assert "Res: fruits confidence" in res_df.columns
    assert "Res: color confidence" in res_df.columns

    # Justification columns
    for base in ['flag', 'fruits', 'color']:
        assert f"Res: {base} justification" in res_df.columns

    # Row-wise value checks
    for i, case in enumerate(_CASES):
        flat = flatten_structured_result(case["structured_result"])
        assert res_df.loc[i, "Res: flag"] == flat["flag"]
        assert res_df.loc[i, "Res: fruits"] == flat["fruits"]
        assert res_df.loc[i, "Res: color"] == flat["color"]

    # Numeric preservation
    assert res_df.loc[6, "Res: color"] == 4

    # fruits confidence None -> NaN
    assert pd.isna(res_df.loc[3, "Res: fruits confidence"])

    # Other fruits confidence values
    for i in [0,1,2,4,5,6,7]:
        flat = flatten_structured_result(_CASES[i]["structured_result"])
        assert res_df.loc[i, "Res: fruits confidence"] == flat["fruits confidence"]

    # No caching
    assert not res_df["Sys: from cache"].any()

    # No exceptions
    assert res_df["Sys: exception"].isna().all()

    # Time taken column present and non-negative
    assert "Sys: time taken" in res_df.columns
    assert (res_df["Sys: time taken"] >= 0).all()


def test_empty_list():
    """
    Mimic the real flow:
      - labels (expected) come in as "[]" like from CSV, then convert_lists -> []
      - structure_callback builds StructuredResult with value=[] (a real list)
      - flatten_structured_result runs inside the callback and (bug) turns [] -> "[]"
    The test FAILS if the (actual) result is still a string, and also verifies no Spurious/Missing.
    """

    # Labels simulate CSV input: "[]" -> convert_lists(source_df) will turn it into []
    source_df = pd.DataFrame([{"empty_list": "[]", "raw_text": "case_empty"}])
    source_df = convert_lists(source_df)

    # Use a callback that mirrors production behavior:
    # build a StructuredResult with value=[], then flatten (this is where bug happens).
    def cb_realistic(row, i, raw_text_column_name):
        sr = StructuredResult(
            groups=[
                StructuredGroup(
                    group_name="g",
                    fields=[
                        # LLM return a string empty list "[]"
                        StructuredField(name="empty_list", value="[]", justification="", confidence="High"),
                    ],
                )
            ]
        )
        # This uses your actual flattening logic (which currently can turn [] -> "[]")
        flat = flatten_structured_result(sr)
        return flat, {}

    # Run full validate pipeline (convert_lists -> process_all -> compare_results_all -> metrics)
    res_df, _ = v.validate(
        source_df=source_df,
        fields=["empty_list"],
        structure_callback=cb_realistic,
        output_folder=None,
        raw_text_column_name="raw_text",
    )

    human_label = res_df.at[0, "empty_list"]        # after convert_lists: should be []
    llm_output   = res_df.at[0, "Res: empty_list"]   # should ALSO be a real list [], not "[]"

    # 1) Catch the bug: actual MUST be a list (will FAIL if flatten turned [] into "[]")
    assert isinstance(human_label, list), f"Human Label not normalized to list: {human_label!r} ({type(human_label).__name__})"
    assert isinstance(llm_output, list),   f"LLM output not normalized to list (flatten may have stringified it): {llm_output!r} ({type(llm_output).__name__})"

    # 2) Make sure not mark as  spurious
    assert res_df.at[0, "Spu: empty_list"] == 0, "Spurious flagged for empty list"
    assert res_df.at[0, "Mis: empty_list"] == 0, "Missing flagged for empty list"

def test_validate_with_none_structure_callback():
    """
    Test validate function when structure_callback is None.
    This case assumes that source_df already contains 'Res: ' columns.
    """
    # First, create a DataFrame with labels
    source_df = pd.DataFrame([c["labels"] for c in _CASES])
    
    # Run the normal validation to get the results with 'Res: ' columns
    res_df_with_callback, _ = v.validate(
        source_df=source_df,
        fields=['flag', 'fruits', 'color'],
        structure_callback=_structure_callback,
        output_folder=None,
        raw_text_column_name='raw_text'
    )
    
    # Extract only the original labels and the 'Res: ' columns to simulate 
    # a DataFrame that already has results
    source_with_results = source_df.copy()
    
    # Add the 'Res: ' columns from the previous run
    res_columns = [col for col in res_df_with_callback.columns if col.startswith('Res: ')]
    for col in res_columns:
        source_with_results[col] = res_df_with_callback[col]
    
    # Now test validate with structure_callback=None
    res_df, metrics_df = v.validate(
        source_df=source_with_results,
        fields=['flag', 'fruits', 'color'],
        structure_callback=None,  # This is the key test case
        output_folder=None,
        raw_text_column_name='raw_text'
    )

    # --- Column order validation ---
    expected_columns = [
        # original non-label columns
        'orphan', 'raw_text',
        # flag group (binary)
        'flag', 'Res: flag', 'Res: flag confidence', 'Res: flag justification',
        'TP: flag', 'FP: flag', 'FN: flag', 'TN: flag',
        # fruits group (non-binary)
        'fruits', 'Res: fruits', 'Res: fruits confidence', 'Res: fruits justification',
        'Cor: fruits', 'Mis: fruits', 'Spu: fruits',
        'Cor: fruits items', 'Mis: fruits items', 'Spu: fruits items',
        'Precision: fruits', 'Recall: fruits', 'F1 score: fruits', 'F2 score: fruits',
        # color group (non-binary)
        'color', 'Res: color', 'Res: color confidence', 'Res: color justification',
        'Cor: color', 'Inc: color', 'Mis: color', 'Spu: color', 'TN: color',
        'Cor: color items', 'Inc: color items', 'Mis: color items', 'Spu: color items'
    ]
    assert list(res_df.columns) == expected_columns

    # --- Verify that results are identical to when using structure_callback ---
    # The comparison and metrics should be the same since we're using the same 'Res: ' columns
    
    # Spot check result dataframe - should match test_validate_basic_no_confidence
    assert res_df.loc[0, 'TP: flag'] == 1
    assert res_df.loc[1, 'FN: flag'] == 1
    assert res_df.loc[2, 'FP: flag'] == 1
    assert res_df.loc[3, 'TN: flag'] == 1

    assert res_df.loc[0, 'Cor: fruits'] == 1
    assert res_df.loc[0, 'Mis: fruits'] == 1
    assert res_df.loc[0, 'Spu: fruits'] == 1
    assert res_df.loc[0, 'Precision: fruits'] == pytest.approx(0.5)

    assert res_df.loc[0, 'Cor: color'] == 1
    assert res_df.loc[1, 'Inc: color'] == 1
    assert res_df.loc[2, 'Spu: color'] == 1
    assert res_df.loc[3, 'Mis: color'] == 1

    # --- Verify that confidence column is present in metrics ---
    assert 'confidence' in metrics_df.columns

    # --- Metrics checks - should match test_validate_basic_no_confidence ---
    assert _metric(metrics_df, 'flag', 'labeled cases') == 8
    assert _metric(metrics_df, 'flag', 'field-present cases') == 8
    assert _metric(metrics_df, 'flag', 'TP') == 2
    assert _metric(metrics_df, 'flag', 'FP') == 1
    assert _metric(metrics_df, 'flag', 'FN') == 3
    assert _metric(metrics_df, 'flag', 'TN') == 2
    assert _metric(metrics_df, 'flag', 'precision (micro)') == pytest.approx(2/3)
    assert _metric(metrics_df, 'flag', 'recall (micro)') == pytest.approx(2/5)
    assert _metric(metrics_df, 'flag', 'F1 score (micro)') == pytest.approx(0.5)
    assert _metric(metrics_df, 'flag', 'accuracy') == pytest.approx(0.5)

    assert _metric(metrics_df, 'fruits', 'labeled cases') == 7
    assert _metric(metrics_df, 'fruits', 'field-present cases') == 5
    assert _metric(metrics_df, 'fruits', 'cor') == 4
    assert _metric(metrics_df, 'fruits', 'mis') == 3
    assert _metric(metrics_df, 'fruits', 'spu') == 3
    assert _metric(metrics_df, 'fruits', 'precision (micro)') == pytest.approx(4/7)
    assert _metric(metrics_df, 'fruits', 'recall (micro)') == pytest.approx(4/7)
    assert _metric(metrics_df, 'fruits', 'F1 score (micro)') == pytest.approx(4/7)

    assert _metric(metrics_df, 'color', 'labeled cases') == 7
    assert _metric(metrics_df, 'color', 'field-present cases') == 4
    assert _metric(metrics_df, 'color', 'cor') == 2
    assert _metric(metrics_df, 'color', 'inc') == 1
    assert _metric(metrics_df, 'color', 'mis') == 1
    assert _metric(metrics_df, 'color', 'spu') == 1
    assert _metric(metrics_df, 'color', 'precision (micro)') == pytest.approx(0.5)
    assert _metric(metrics_df, 'color', 'recall (micro)') == pytest.approx(0.5)
    assert _metric(metrics_df, 'color', 'F1 score (micro)') == pytest.approx(0.5)

    # --- TN reporting for the scalar field, same data as basic test ---
    assert _metric(metrics_df, 'color', 'TN') == 2
    assert _metric(metrics_df, 'color', 'specificity') == pytest.approx(2/3)
    assert pd.isna(_metric(metrics_df, 'fruits', 'TN'))

    # --- Verify that no system columns from process_all are present ---
    # Since structure_callback was None, process_all was not called, so these shouldn't exist
    assert 'Sys: from cache' not in res_df.columns
    assert 'Sys: exception' not in res_df.columns  
    assert 'Sys: time taken' not in res_df.columns
     
def test_metrics_with_confidence_levels():
    """
    Test that get_metrics generates metrics for all available confidence levels and overall.
    """
    source_df = pd.DataFrame([c["labels"] for c in _CASES])

    res_df, metrics_df = v.validate(
        source_df=source_df,
        fields=['flag', 'fruits', 'color'],
        structure_callback=_structure_callback,
        output_folder=None,
        raw_text_column_name='raw_text'
    )

    # --- Verify that confidence column is present ---
    assert 'confidence' in metrics_df.columns

    # --- Verify that Overall confidence level is present for all fields ---
    assert len(metrics_df[metrics_df.confidence == 'Overall']) > 0
    
    # Check that each field has an Overall entry
    for field in ['flag', 'fruits', 'color']:
        overall_rows = metrics_df[(metrics_df.field == field) & (metrics_df.confidence == 'Overall')]
        assert len(overall_rows) == 1, f"Field {field} should have exactly one Overall entry"

    # --- Verify specific confidence levels are present if they exist in the data ---
    # Our test data includes 'High', 'Low', etc. confidence levels
    confidence_levels = metrics_df['confidence'].dropna().unique()
    assert 'Overall' in confidence_levels
    
    # Check for specific confidence levels that should be in our test data
    expected_confidence_levels = ['High', 'Low']
    for conf_level in expected_confidence_levels:
        if conf_level in confidence_levels:
            # Verify that at least some fields have metrics for this confidence level
            conf_rows = metrics_df[metrics_df.confidence == conf_level]
            assert len(conf_rows) > 0, f"Should have at least some rows for confidence level {conf_level}"

def test_validate_fully_labelled_binary_field():
    """
    Regression test for ONC-12248: a FULLY labelled binary field (no NaN rows) passed
    through validate with structure_callback=None must produce correct confusion counts.

    When the binary column has no NaN, convert_lists (via DataFrame.map) re-infers it to a
    numpy bool dtype, so iterrows() yields numpy.bool_ scalars. Comparing those by identity
    (numpy.bool_(True) is True == False) used to silently zero out every confusion count.
    """
    src = pd.DataFrame({
        "Has metastasis": pd.Series([True, False, True, False], dtype=bool),
        "Res: Has metastasis": pd.Series([True, False, True, True], dtype=bool),
    })

    res_df, metrics_df = v.validate(
        src,
        ["Has metastasis"],
        structure_callback=None,
        output_folder=None,
    )

    # --- Per-row confusion checks (res_df) ---
    # row0: expected True, actual True  -> TP
    # row1: expected False, actual False -> TN
    # row2: expected True, actual True  -> TP
    # row3: expected False, actual True  -> FP
    assert res_df.loc[0, 'TP: Has metastasis'] == 1
    assert res_df.loc[1, 'TN: Has metastasis'] == 1
    assert res_df.loc[2, 'TP: Has metastasis'] == 1
    assert res_df.loc[3, 'FP: Has metastasis'] == 1

    # This field has no confidence data, so get_metrics drops the 'confidence' column and
    # there is a single (Overall) row per field; look it up directly by field.
    def _agg(name):
        return metrics_df.loc[metrics_df.field == 'Has metastasis', name].iloc[0]

    # --- Aggregate confusion counts ---
    assert _agg('TP') == 2
    assert _agg('FP') == 1
    assert _agg('FN') == 0
    assert _agg('TN') == 1

    # --- Aggregate metrics ---
    assert _agg('precision (micro)') == pytest.approx(2/3)
    assert _agg('recall (micro)') == pytest.approx(1.0)
    assert _agg('F1 score (micro)') == pytest.approx(0.8)

def test_scalar_field_tn_reporting():
    """TN (true negatives) must be reported for scalar fields, per case and
    aggregated, and the reported TN must be exactly the value used for specificity.

    Per-case definition: TN = 1 iff the case was labeled as "No information" (label '-')
    AND the prediction is empty. Unlabeled cases have TN undefined (NaN). TN is not
    defined for list fields.
    """
    src = pd.DataFrame({
        "diagnosis":      ["cancer", "cancer", "cancer", "-",      "-", "-", None],
        "Res: diagnosis": ["cancer", "other",  "",       "cancer", "",  "-", "cancer"],
        "drugs":          [["a"],    ["a"],    [],       ["a"],    [],  "-", None],
        "Res: drugs":     [["a"],    ["b"],    ["a"],    [],       [],  [],  ["a"]],
    })

    res_df, metrics_df = v.validate(
        src, ["diagnosis", "drugs"], structure_callback=None, output_folder=None
    )

    # --- Per-case TN column for the scalar field ---
    # label present, prediction equal -> Cor, TN=0
    assert res_df.loc[0, 'Cor: diagnosis'] == 1 and res_df.loc[0, 'TN: diagnosis'] == 0
    # label present, prediction different -> Inc, TN=0
    assert res_df.loc[1, 'Inc: diagnosis'] == 1 and res_df.loc[1, 'TN: diagnosis'] == 0
    # label present, prediction empty -> Mis, TN=0
    assert res_df.loc[2, 'Mis: diagnosis'] == 1 and res_df.loc[2, 'TN: diagnosis'] == 0
    # label empty ('-'), prediction present -> Spu, TN=0
    assert res_df.loc[3, 'Spu: diagnosis'] == 1 and res_df.loc[3, 'TN: diagnosis'] == 0
    # label empty ('-'), prediction empty -> TN=1
    assert res_df.loc[4, 'TN: diagnosis'] == 1
    assert res_df.loc[5, 'TN: diagnosis'] == 1
    # not labeled -> TN undefined
    assert pd.isna(res_df.loc[6, 'TN: diagnosis'])

    # --- List fields get no TN columns at all ---
    assert 'TN: drugs' not in res_df.columns
    assert 'TN: drugs items' not in res_df.columns

    # --- Aggregated metrics ---
    diag = metrics_df.loc[metrics_df.field == 'diagnosis'].iloc[0]
    # aggregate TN is the sum of the per-case column (rows 4 and 5)
    assert diag['TN'] == 2
    assert diag['TN'] == res_df['TN: diagnosis'].sum()
    # matches the label-empty accounting: labeled(6) - field-present(3) - spu(1) = 2
    assert diag['TN'] == diag['labeled cases'] - diag['field-present cases'] - diag['spu']
    # specificity uses exactly the reported TN: TN / (TN + spu) = 2 / (2 + 1)
    assert diag['specificity'] == pytest.approx(2/3)

    # TN stays undefined for list fields in the metrics too
    drugs = metrics_df.loc[metrics_df.field == 'drugs'].iloc[0]
    assert pd.isna(drugs['TN'])
    assert pd.isna(drugs['specificity'])


def test_validate_hierarchy_partial_match():
    """End-to-end: passing a PER-FIELD hierarchy to validate() (structure_callback=None,
    results supplied via 'Res: ' columns) makes a parent-of-label prediction score as a
    Partial worth 0.5 in precision & recall.

    Fields:
      - 'grade'  : has a hierarchy {'g3': 'high'}; one labeled row where the prediction
                   'high' is the DIRECT parent of the labeled child 'g3' -> pure partial hit.
      - 'exact'  : no hierarchy; every row is an exact match -> micro F1 == 1.0.
      - 'wrong'  : no hierarchy; every row is an unrelated wrong prediction -> Inc, micro 0.
    """
    src = pd.DataFrame({
        'grade':      ['g3',  None, None],
        'Res: grade': ['high', None, None],
        'exact':      ['a', 'b', 'c'],
        'Res: exact': ['a', 'b', 'c'],
        'wrong':      ['x', 'y', 'm'],
        'Res: wrong': ['z', 'w', 'n'],
    })

    res_df, metrics_df = v.validate(
        src,
        ['grade', 'exact', 'wrong'],
        structure_callback=None,
        output_folder=None,
        hierarchy={'grade': {'g3': 'high'}},
    )

    # No confidence columns in this data -> get_metrics drops 'confidence', one row per field.
    def _agg(field, name):
        return metrics_df.loc[metrics_df.field == field, name].iloc[0]

    # ---- Per-row: the parent-of-label prediction is a Partial ----
    assert 'Par: grade' in res_df.columns
    assert res_df.loc[0, 'Par: grade'] == 1
    assert res_df.loc[0, 'Cor: grade'] == 0
    assert res_df.loc[0, 'Inc: grade'] == 0

    # ---- Metrics for the hierarchical field: par reflected, micro F1 == 0.5 ----
    # Only row0 is labeled: cor=0, par=1, inc=0, spu=0, mis=0
    # precision = (0 + 0.5*1) / (0 + 0 + 1 + 0) = 0.5
    # recall    = (0 + 0.5*1) / (0 + 0 + 1 + 0) = 0.5
    # F1        = 2*0.5*0.5 / (0.5 + 0.5)       = 0.5
    assert _agg('grade', 'par') == 1
    assert _agg('grade', 'cor') == 0
    assert _agg('grade', 'precision (micro)') == pytest.approx(0.5)
    assert _agg('grade', 'recall (micro)') == pytest.approx(0.5)
    assert _agg('grade', 'F1 score (micro)') == pytest.approx(0.5)

    # ---- Exact-match field (no hierarchy): scores 1.0, no Par column ----
    assert 'Par: exact' not in res_df.columns
    assert res_df.loc[0, 'Cor: exact'] == 1
    assert _agg('exact', 'cor') == 3
    assert _agg('exact', 'precision (micro)') == pytest.approx(1.0)
    assert _agg('exact', 'F1 score (micro)') == pytest.approx(1.0)

    # ---- Wrong field (no hierarchy): scores as Inc / 0, no Par column ----
    assert 'Par: wrong' not in res_df.columns
    assert res_df.loc[0, 'Inc: wrong'] == 1
    assert res_df.loc[0, 'Cor: wrong'] == 0
    assert _agg('wrong', 'inc') == 3
    assert _agg('wrong', 'cor') == 0
    assert _agg('wrong', 'precision (micro)') == pytest.approx(0.0)
    assert _agg('wrong', 'F1 score (micro)') == 0


def test_reorder_result_columns():
    """Test that _reorder_result_columns groups columns with the same base name together."""
    
    # Create test data with columns that should be grouped
    test_columns = [
        'Patient ID',
        'Document ID', 
        'Document Text',
        'Document Date',
        'First Primary Diagnosis Matches Label',
        'First Primary Diagnosis Correct?',
        'First Primary Diagnosis Comment',
        'First Primary Histology Matches Label',
        'First Primary Histology Correct?',
        'First Primary Histology Comment',
        'Treatment Drugs Matches Label',
        'Differences Count Treatment Drugs - Treatment Drugs Label',
        'Treatment Drugs Correct?',
        'Treatment Drugs Comment',
        'First Primary Diagnosis',
        'Res: First Primary Diagnosis',
        'Res: First Primary Diagnosis confidence',
        'Res: First Primary Diagnosis justification',
        'Cor: First Primary Diagnosis',
        'Inc: First Primary Diagnosis',
        'Mis: First Primary Diagnosis',
        'Spu: First Primary Diagnosis',
        'Cor: First Primary Diagnosis items',
        'Inc: First Primary Diagnosis items',
        'Mis: First Primary Diagnosis items',
        'Spu: First Primary Diagnosis items',
        'First Primary Histology',
        'Res: First Primary Histology',
        'Res: First Primary Histology confidence',
        'Res: First Primary Histology justification',
        'Cor: First Primary Histology',
        'Inc: First Primary Histology',
        'Mis: First Primary Histology',
        'Spu: First Primary Histology',
        'Cor: First Primary Histology items',
        'Inc: First Primary Histology items',
        'Mis: First Primary Histology items',
        'Spu: First Primary Histology items',
        'Treatment Drugs',
        'Res: Treatment Drugs',
        'Cor: Treatment Drugs',
        'Mis: Treatment Drugs',
        'Spu: Treatment Drugs',
        'Cor: Treatment Drugs items',
        'Mis: Treatment Drugs items',
        'Spu: Treatment Drugs items',
        'Precision: Treatment Drugs',
        'Recall: Treatment Drugs',
        'F1 score: Treatment Drugs',
        'F2 score: Treatment Drugs',
        'Sys: exception',
        'Sys: time taken'
    ]
    
    # Create DataFrame with test data
    test_data = {col: [0] for col in test_columns}
    df = pd.DataFrame(test_data)
    
    # Apply the reordering function
    reordered_df = v._reorder_result_columns(df)
    reordered_columns = list(reordered_df.columns)
    
    # Expected order: ungrouped columns first, then grouped by base name
    expected_order = [
        # Ungrouped columns (don't start with any base name)
        'Patient ID',
        'Document ID', 
        'Document Text',
        'Document Date',
        'Differences Count Treatment Drugs - Treatment Drugs Label',
        
        # First Primary Diagnosis group
        'First Primary Diagnosis Matches Label',
        'First Primary Diagnosis Correct?',
        'First Primary Diagnosis Comment',
        'First Primary Diagnosis',
        'Res: First Primary Diagnosis',
        'Res: First Primary Diagnosis confidence',
        'Res: First Primary Diagnosis justification',
        'Cor: First Primary Diagnosis',
        'Inc: First Primary Diagnosis',
        'Mis: First Primary Diagnosis',
        'Spu: First Primary Diagnosis',
        'Cor: First Primary Diagnosis items',
        'Inc: First Primary Diagnosis items',
        'Mis: First Primary Diagnosis items',
        'Spu: First Primary Diagnosis items',
        
        # First Primary Histology group
        'First Primary Histology Matches Label',
        'First Primary Histology Correct?',
        'First Primary Histology Comment',
        'First Primary Histology',
        'Res: First Primary Histology',
        'Res: First Primary Histology confidence',
        'Res: First Primary Histology justification',
        'Cor: First Primary Histology',
        'Inc: First Primary Histology',
        'Mis: First Primary Histology',
        'Spu: First Primary Histology',
        'Cor: First Primary Histology items',
        'Inc: First Primary Histology items',
        'Mis: First Primary Histology items',
        'Spu: First Primary Histology items',
        
        # Treatment Drugs group
        'Treatment Drugs Matches Label',
        'Treatment Drugs Correct?',
        'Treatment Drugs Comment',
        'Treatment Drugs',
        'Res: Treatment Drugs',
        'Cor: Treatment Drugs',
        'Mis: Treatment Drugs',
        'Spu: Treatment Drugs',
        'Cor: Treatment Drugs items',
        'Mis: Treatment Drugs items',
        'Spu: Treatment Drugs items',
        'Precision: Treatment Drugs',
        'Recall: Treatment Drugs',
        'F1 score: Treatment Drugs',
        'F2 score: Treatment Drugs',
        
        # System columns
        'Sys: exception',
        'Sys: time taken'
    ]
    
    # Verify the order matches expectation
    assert reordered_columns == expected_order, f"Column order mismatch.\nExpected: {expected_order}\nActual: {reordered_columns}"
    
    # Verify that related columns are grouped together
    def find_column_index(col_name):
        return reordered_columns.index(col_name)
    
    # Test First Primary Diagnosis group
    diagnosis_base_idx = find_column_index('First Primary Diagnosis')
    diagnosis_matches_idx = find_column_index('First Primary Diagnosis Matches Label')
    diagnosis_correct_idx = find_column_index('First Primary Diagnosis Correct?')
    diagnosis_comment_idx = find_column_index('First Primary Diagnosis Comment')
    
    # All related columns should come before the base column
    assert diagnosis_matches_idx < diagnosis_base_idx, "Related columns should come before base column"
    assert diagnosis_correct_idx < diagnosis_base_idx, "Related columns should come before base column"
    assert diagnosis_comment_idx < diagnosis_base_idx, "Related columns should come before base column"
    
    # Related columns should be consecutive
    assert diagnosis_correct_idx == diagnosis_matches_idx + 1, "Related columns should be consecutive"
    assert diagnosis_comment_idx == diagnosis_correct_idx + 1, "Related columns should be consecutive"
    
    # Test Treatment Drugs group
    drugs_base_idx = find_column_index('Treatment Drugs')
    drugs_matches_idx = find_column_index('Treatment Drugs Matches Label')
    drugs_correct_idx = find_column_index('Treatment Drugs Correct?')
    drugs_comment_idx = find_column_index('Treatment Drugs Comment')
    
    # All related columns should come before the base column
    assert drugs_matches_idx < drugs_base_idx, "Related columns should come before base column"
    assert drugs_correct_idx < drugs_base_idx, "Related columns should come before base column"
    assert drugs_comment_idx < drugs_base_idx, "Related columns should come before base column"
    
    # Related columns should be consecutive
    assert drugs_correct_idx == drugs_matches_idx + 1, "Related columns should be consecutive"
    assert drugs_comment_idx == drugs_correct_idx + 1, "Related columns should be consecutive"
    
    print("✓ All tests passed! Column reordering works correctly.")

# --- derived_fields: a scored field the comparison_callback creates -------------------
# Mirrors the real consumer shape: the gold labels live in a 'labels' column, the model
# output arrives as 'Res: predicted spans', and the comparison_callback derives the scored
# 'spans' field from 'labels' and writes its own TP:/FP:/FN: counts. Nothing ever supplies
# a 'spans' column, which is exactly what validate()'s missing-column guard used to reject.

_SPAN_CASES = [
    {'labels': ['a', 'b'], 'predicted': ['a', 'b']},  # 2 hits
    {'labels': ['c', 'd'], 'predicted': ['c', 'x']},  # 1 hit, 1 spurious, 1 missed
    {'labels': ['e'],      'predicted': []},          # 1 missed
]

# TP=3, FP=1, FN=2 pooled over the three cases
_SPAN_PRECISION = 3 / 4
_SPAN_RECALL = 3 / 5


def _span_structure_callback(row, i, raw_text_column_name):
    """Emits only the model output ('Res: predicted spans'). It deliberately never emits
    'Res: spans', so the built-in scoring path has nothing to score for the derived field —
    the comparison_callback owns it end to end."""
    return {'predicted spans': _SPAN_CASES[i]['predicted']}, {}


def _span_comparison_callback(row, i, raw_text_column_name):
    """Derives the scored field from the label column and scores it itself, the way a
    consumer with its own span matching does."""
    golden_spans = list(row['labels'])
    predicted = list(row['Res: predicted spans'])
    row['spans'] = golden_spans
    row['TP: spans'] = len([s for s in predicted if s in golden_spans])
    row['FP: spans'] = len([s for s in predicted if s not in golden_spans])
    row['FN: spans'] = len([s for s in golden_spans if s not in predicted])


def _span_source_df(with_placeholder_column=False):
    src = pd.DataFrame({
        'labels': [c['labels'] for c in _SPAN_CASES],
        'raw_text': [f'text {i}' for i in range(len(_SPAN_CASES))],
    })
    if with_placeholder_column:
        # the workaround derived_fields removes: a meaningless column of [] placeholders,
        # hand-added purely to satisfy the missing-column guard
        src['spans'] = [[] for _ in _SPAN_CASES]
    return src


def _assert_span_metrics(res_df, metrics_df):
    """The derived field must be scored for real, not merely present in the frame."""
    def _agg(name):
        return metrics_df.loc[metrics_df.field == 'spans', name].iloc[0]

    # the callback created both the field and its counts
    assert 'spans' in res_df.columns
    assert res_df.loc[0, 'spans'] == ['a', 'b']
    assert res_df.loc[0, 'TP: spans'] == 2
    assert res_df.loc[1, 'FP: spans'] == 1
    assert res_df.loc[2, 'FN: spans'] == 1

    # get_metrics took the binary TP:/FP:/FN: branch and aggregated the callback's counts
    assert _agg('labeled cases') == 3
    assert _agg('field-present cases') == 3
    assert _agg('TP') == 3
    assert _agg('FP') == 1
    assert _agg('FN') == 2
    assert _agg('precision (micro)') == pytest.approx(_SPAN_PRECISION)
    assert _agg('recall (micro)') == pytest.approx(_SPAN_RECALL)
    assert _agg('F1 score (micro)') == pytest.approx(
        2 * _SPAN_PRECISION * _SPAN_RECALL / (_SPAN_PRECISION + _SPAN_RECALL)
    )


def test_validate_derived_field_absent_from_source():
    """A field declared in derived_fields need not be a column in source_df: the
    comparison_callback creates it during scoring, and the run completes with real metrics
    for it. Without derived_fields this raised 'The following fields are missing from
    source_df', before the callback ever ran."""
    src = _span_source_df()
    assert 'spans' not in src.columns

    res_df, metrics_df = v.validate(
        source_df=src,
        fields=['spans'],
        structure_callback=_span_structure_callback,
        output_folder=None,
        raw_text_column_name='raw_text',
        comparison_callback=_span_comparison_callback,
        derived_fields=('spans',),
    )

    _assert_span_metrics(res_df, metrics_df)


def test_validate_derived_field_present_as_placeholder_column():
    """Back-compat: a derived field that IS present in source_df (the historical workaround
    of a column full of [] placeholders) is accepted with no error and no warning, and
    scores identically to the absent case for an equivalent callback."""
    src_placeholder = _span_source_df(with_placeholder_column=True)
    assert 'spans' in src_placeholder.columns

    res_df, metrics_df = v.validate(
        source_df=src_placeholder,
        fields=['spans'],
        structure_callback=_span_structure_callback,
        output_folder=None,
        raw_text_column_name='raw_text',
        comparison_callback=_span_comparison_callback,
        derived_fields=('spans',),
    )

    _assert_span_metrics(res_df, metrics_df)

    # ---- and the metrics are the same frame as the no-placeholder-column run ----
    _, metrics_without_column = v.validate(
        source_df=_span_source_df(),
        fields=['spans'],
        structure_callback=_span_structure_callback,
        output_folder=None,
        raw_text_column_name='raw_text',
        comparison_callback=_span_comparison_callback,
        derived_fields=('spans',),
    )
    pd.testing.assert_frame_equal(metrics_df, metrics_without_column)


def test_validate_derived_field_not_in_fields():
    """Declaring a derived field that is not among the scored 'fields' exempts nothing —
    it is a caller mistake (usually a typo), not a feature."""
    with pytest.raises(ValueError, match="derived_fields are not in fields"):
        v.validate(
            source_df=_span_source_df(),
            fields=['labels'],
            structure_callback=_span_structure_callback,
            output_folder=None,
            raw_text_column_name='raw_text',
            comparison_callback=_span_comparison_callback,
            derived_fields=('spans',),
        )


def test_validate_derived_fields_require_comparison_callback():
    """Without a comparison_callback nothing would ever create the derived column, so say
    so up front instead of failing later."""
    with pytest.raises(ValueError, match="require a comparison_callback"):
        v.validate(
            source_df=_span_source_df(),
            fields=['spans'],
            structure_callback=_span_structure_callback,
            output_folder=None,
            raw_text_column_name='raw_text',
            comparison_callback=None,
            derived_fields=('spans',),
        )


def test_validate_derived_fields_rejects_bare_string():
    """A bare string would iterate into single characters ('spans' -> 's','p','a',...) and
    silently exempt names nobody declared, so it is a TypeError."""
    with pytest.raises(TypeError, match="not a single string"):
        v.validate(
            source_df=_span_source_df(),
            fields=['spans'],
            structure_callback=_span_structure_callback,
            output_folder=None,
            raw_text_column_name='raw_text',
            comparison_callback=_span_comparison_callback,
            derived_fields='spans',
        )


def test_validate_missing_non_derived_field_still_rejected():
    """derived_fields narrows the missing-column guard, it does not disable it: a scored
    field that is neither in source_df nor declared derived still raises the original error
    with its original message. That guard is what catches a misspelled field name."""
    with pytest.raises(
        ValueError,
        match=r"^The following fields are missing from source_df: \['typo'\]$",
    ):
        v.validate(
            source_df=_span_source_df(),
            fields=['spans', 'typo'],
            structure_callback=_span_structure_callback,
            output_folder=None,
            raw_text_column_name='raw_text',
            comparison_callback=_span_comparison_callback,
            derived_fields=('spans',),
        )


def test_validate_derived_field_not_created_by_callback():
    """A comparison_callback that does not deliver a declared derived field gets a clear
    ValueError naming it — not the bare `KeyError: 'spans'` that get_metrics would raise
    from field_df[field].count()."""
    def _callback_that_forgets(row, i, raw_text_column_name):
        row['something else'] = 1  # never writes 'spans'

    with pytest.raises(ValueError, match="derived_fields are still missing after comparison"):
        v.validate(
            source_df=_span_source_df(),
            fields=['spans'],
            structure_callback=_span_structure_callback,
            output_folder=None,
            raw_text_column_name='raw_text',
            comparison_callback=_callback_that_forgets,
            derived_fields=('spans',),
        )


# --- A scored field must end up scored: clear ValueError, not a bare KeyError (ONC-13242) ---

def _two_field_source_df():
    return pd.DataFrame({
        'colour': ['red', 'green', 'blue'],
        'shape': ['round', 'square', 'flat'],
        'raw_text': ['text 0', 'text 1', 'text 2'],
    })


def _colour_only_structure_callback(row, i, raw_text_column_name):
    """Returns 'colour' for every row and never returns 'shape'."""
    return {'colour': row['colour']}, {}


def _agg(metrics_df, field, name):
    return metrics_df.loc[metrics_df.field == field, name].iloc[0]


def test_validate_field_never_returned_by_structure_callback():
    """A scored field the structure_callback returns for no row has no 'Res: ' column, so
    nothing scores it. That is a ValueError naming the field and what to do, not the bare
    `KeyError: 'Cor: shape'` get_metrics would raise."""
    with pytest.raises(ValueError, match="have no result column to score") as excinfo:
        v.validate(
            source_df=_two_field_source_df(),
            fields=['colour', 'shape'],
            structure_callback=_colour_only_structure_callback,
            output_folder=None,
        )

    message = str(excinfo.value)
    assert "['shape']" in message      # only the field with no result is named
    assert "structure_callback must return a key named exactly as the field" in message


def test_validate_names_every_field_without_result_column():
    """Every scored field with no result column is named, in the order of 'fields'."""
    def _returns_unrelated_key(row, i, raw_text_column_name):
        return {'size': 'big'}, {}

    with pytest.raises(
        ValueError,
        match=r"^The following fields have no result column to score: \['colour', 'shape'\]\.",
    ):
        v.validate(
            source_df=_two_field_source_df(),
            fields=['colour', 'shape'],
            structure_callback=_returns_unrelated_key,
            output_folder=None,
        )


def test_validate_field_without_result_column_is_reported_before_comparison(monkeypatch):
    """With no comparison_callback the missing result column is known as soon as the
    structuring pass is done, so the comparison does not run."""
    def _must_not_run(*args, **kwargs):
        raise AssertionError("compare_results_all ran")

    monkeypatch.setattr(v, 'compare_results_all', _must_not_run)

    with pytest.raises(ValueError, match="have no result column to score"):
        v.validate(
            source_df=_two_field_source_df(),
            fields=['colour', 'shape'],
            structure_callback=_colour_only_structure_callback,
            output_folder=None,
        )


def test_validate_result_column_removed_by_drop_columns():
    """Dropping a scored field's 'Res: ' column leaves it just as unscorable."""
    src = _two_field_source_df()
    src['Res: colour'] = src['colour']
    src['Res: shape'] = src['shape']

    with pytest.raises(ValueError, match=r"have no result column to score: \['shape'\]"):
        v.validate(
            source_df=src,
            fields=['colour', 'shape'],
            structure_callback=None,
            output_folder=None,
            drop_columns=['Res: shape'],
        )


def test_validate_field_returned_for_some_rows_only_is_scored():
    """A field returned for some rows only does have a 'Res: ' column, so it is scored: the
    rows without a result count as an empty prediction (Missing)."""
    def _shape_for_first_row_only(row, i, raw_text_column_name):
        res = {'colour': row['colour']}
        if i == 0:
            res['shape'] = row['shape']
        return res, {}

    res_df, metrics_df = v.validate(
        source_df=_two_field_source_df(),
        fields=['colour', 'shape'],
        structure_callback=_shape_for_first_row_only,
        output_folder=None,
    )

    assert res_df['Cor: shape'].tolist() == [1, 0, 0]
    assert res_df['Mis: shape'].tolist() == [0, 1, 1]
    assert res_df['Spu: shape'].tolist() == [0, 0, 0]
    assert _agg(metrics_df, 'shape', 'cor') == 1
    assert _agg(metrics_df, 'shape', 'mis') == 2
    assert _agg(metrics_df, 'shape', 'spu') == 0
    assert _agg(metrics_df, 'shape', 'recall (micro)') == pytest.approx(1 / 3)
    assert _agg(metrics_df, 'colour', 'cor') == 3


def test_validate_field_without_result_column_scored_by_comparison_callback():
    """A comparison_callback may score a field itself. Such a field needs no 'Res: ' column,
    whether or not it is declared in derived_fields, so it is not rejected."""
    def _scores_shape(row, i, raw_text_column_name):
        row['TP: shape'] = 1 if i < 2 else 0
        row['FP: shape'] = 0
        row['FN: shape'] = 0 if i < 2 else 1

    res_df, metrics_df = v.validate(
        source_df=_two_field_source_df(),
        fields=['colour', 'shape'],
        structure_callback=_colour_only_structure_callback,
        output_folder=None,
        comparison_callback=_scores_shape,
    )

    assert 'Res: shape' not in res_df.columns
    assert _agg(metrics_df, 'shape', 'TP') == 2
    assert _agg(metrics_df, 'shape', 'FP') == 0
    assert _agg(metrics_df, 'shape', 'FN') == 1
    assert _agg(metrics_df, 'shape', 'recall (micro)') == pytest.approx(2 / 3)
    assert _agg(metrics_df, 'colour', 'cor') == 3


def test_validate_field_left_unscored_by_comparison_callback():
    """With a comparison_callback a missing 'Res: ' column is not an error by itself, as the
    callback may write the counts. When it has run and the field still has none, that is a
    ValueError naming the field."""
    def _scores_nothing(row, i, raw_text_column_name):
        row['note'] = 'seen'

    with pytest.raises(ValueError, match=r"^The following fields were not scored: \['shape'\]\."):
        v.validate(
            source_df=_two_field_source_df(),
            fields=['colour', 'shape'],
            structure_callback=_colour_only_structure_callback,
            output_folder=None,
            comparison_callback=_scores_nothing,
        )


def test_validate_field_partly_scored_by_comparison_callback():
    """Counts get_metrics reads together must all be there: 'TP: ' without 'FP: '/'FN: ' is
    reported the same way."""
    def _writes_tp_only(row, i, raw_text_column_name):
        row['TP: shape'] = 1

    with pytest.raises(ValueError, match=r"were not scored: \['shape'\]"):
        v.validate(
            source_df=_two_field_source_df(),
            fields=['colour', 'shape'],
            structure_callback=_colour_only_structure_callback,
            output_folder=None,
            comparison_callback=_writes_tp_only,
        )


# --- a source with no rows -------------------------------------------------------------------

_SCALAR_COLUMNS = ['Cor: dose', 'Inc: dose', 'Mis: dose', 'Spu: dose', 'TN: dose',
                   'Cor: dose items', 'Inc: dose items', 'Mis: dose items', 'Spu: dose items']


def _no_rows(columns=('dose', 'Res: dose')):
    return pd.DataFrame(columns=list(columns))


@pytest.mark.parametrize('fields', [['dose'], None], ids=['given fields', 'inferred fields'])
def test_validate_source_without_rows(fields):
    """A source with no rows is scored like any other: the results have the columns a case
    gets and no rows, and the field has zero labeled cases, zero counts and no score."""
    res_df, metrics_df = v.validate(_no_rows(), fields, None)

    assert len(res_df) == 0
    assert list(res_df.columns) == ['dose', 'Res: dose'] + _SCALAR_COLUMNS
    assert metrics_df.to_csv(index=False).splitlines() == [
        'field,labeled cases,field-present cases,TN,cor,inc,mis,spu',
        'exceptions,0,,,,,,',
        'dose,0,0.0,0.0,0.0,0.0,0.0,0.0',
    ]


def test_validate_source_without_rows_matches_a_source_without_labels():
    """No rows give the columns, in results and metrics, and the field's metrics that rows
    without a label give."""
    res_df, metrics_df = v.validate(_no_rows(), ['dose'], None)
    unlabelled_res_df, unlabelled_metrics_df = v.validate(
        pd.DataFrame({'dose': [None, None], 'Res: dose': ['x', None]}), ['dose'], None)

    assert list(res_df.columns) == list(unlabelled_res_df.columns)
    assert list(metrics_df.columns) == list(unlabelled_metrics_df.columns)
    assert metrics_df.to_csv(index=False).splitlines()[2] == unlabelled_metrics_df.to_csv(index=False).splitlines()[2]
    assert metrics_df['labeled cases'].tolist() == [0, 0]
    assert unlabelled_metrics_df['labeled cases'].tolist() == [2, 0]


def test_validate_source_without_rows_writes_its_files(tmp_path):
    """The files are written: the results hold the header alone."""
    source_df = pd.DataFrame(columns=['dose', 'Res: dose'], index=pd.Index([], name='Case No'))

    v.validate(source_df, ['dose'], None, output_folder=str(tmp_path), file_prefix='run')

    assert sorted(f.name for f in tmp_path.iterdir()) == ['run metrics.csv', 'run results.csv']
    assert (tmp_path / 'run results.csv').read_text(encoding='utf-8').splitlines() == [
        'Case No,dose,Res: dose,' + ','.join(_SCALAR_COLUMNS),
    ]
    assert (tmp_path / 'run metrics.csv').read_text(encoding='utf-8').splitlines() == [
        'field,labeled cases,field-present cases,TN,cor,inc,mis,spu',
        'exceptions,0,,,,,,',
        'dose,0,0.0,0.0,0.0,0.0,0.0,0.0',
    ]


def test_validate_source_without_rows_keeps_index_dtypes_and_field_kinds():
    """The input columns keep their dtype and the index its name; a boolean field gets the
    binary counts and a field with a hierarchy its 'Par: ' columns."""
    source_df = pd.DataFrame({
        'dose': pd.Series([], dtype='float32'), 'Res: dose': pd.Series([], dtype='float64'),
        'flag': pd.Series([], dtype=bool), 'Res: flag': pd.Series([], dtype=bool),
    }, index=pd.Index([], name='Case No', dtype='int64'))

    res_df, metrics_df = v.validate(source_df, ['dose', 'flag'], None, hierarchy={'dose': {'a': 'b'}})

    assert list(res_df.columns) == [
        'dose', 'Res: dose', 'Cor: dose', 'Inc: dose', 'Mis: dose', 'Spu: dose', 'Par: dose', 'TN: dose',
        'Cor: dose items', 'Inc: dose items', 'Mis: dose items', 'Spu: dose items', 'Par: dose items',
        'flag', 'Res: flag', 'TP: flag', 'FP: flag', 'FN: flag', 'TN: flag',
    ]
    assert [str(res_df[c].dtype) for c in source_df.columns] == ['float32', 'float64', 'bool', 'bool']
    assert res_df.index.name == 'Case No' and str(res_df.index.dtype) == 'int64' and len(res_df) == 0
    assert metrics_df.to_csv(index=False).splitlines() == [
        'field,labeled cases,field-present cases,TP,TN,FP,FN,cor,inc,mis,spu,par',
        'exceptions,0,,,,,,,,,,',
        'dose,0,0.0,,0.0,,,0.0,0.0,0.0,0.0,0.0',
        'flag,0,0.0,0.0,0.0,0.0,0.0,,,,,',
    ]


@pytest.mark.parametrize('max_workers, use_threads', [(1, True), (2, True)])
def test_validate_source_without_rows_with_structure_callback(max_workers, use_threads):
    """With a structure_callback, which is not called: each field gets its 'Res: ' column
    and the results the system columns of a processed case."""
    calls = []

    def structure_callback(row, i, raw_text_column_name):
        calls.append(i)
        return {'dose': 'x'}, {}

    res_df, metrics_df = v.validate(_no_rows(['raw_text', 'dose']), ['dose'], structure_callback,
                                    max_workers=max_workers, use_threads=use_threads)

    assert calls == []
    assert len(res_df) == 0
    assert list(res_df.columns) == ['raw_text', 'dose', 'Res: dose'] + _SCALAR_COLUMNS + [
        'Sys: exception', 'Sys: time taken']
    assert metrics_df.to_csv(index=False).splitlines() == [
        'field,labeled cases,field-present cases,TN,cor,inc,mis,spu',
        'exceptions,0,0,,,,,',
        'dose,0,0,0.0,0.0,0.0,0.0,0.0',
    ]


def test_validate_source_without_rows_with_comparison_callback():
    """The comparison_callback is not called either, so a field only it would create or
    score has zero labeled cases and no counts."""
    calls = []

    res_df, metrics_df = v.validate(
        _no_rows(['dose', 'Res: dose', 'Res: spans']), ['dose', 'spans'], None,
        comparison_callback=lambda row, i, raw_text_column_name: calls.append(i),
        derived_fields=['spans'])

    assert calls == []
    assert list(res_df.columns) == ['dose', 'Res: dose'] + _SCALAR_COLUMNS + ['Res: spans']
    assert metrics_df.to_csv(index=False).splitlines() == [
        'field,labeled cases,field-present cases,TN,cor,inc,mis,spu',
        'exceptions,0,,,,,,',
        'dose,0,0.0,0.0,0.0,0.0,0.0,0.0',
        'spans,0,0.0,,,,,',
    ]


@pytest.mark.parametrize('columns, fields, drop_columns, structure_callback, message', [
    (['dose', 'Res: dose'], ['ghost'], [], None, r"fields are missing from source_df: \['ghost'\]"),
    (['dose'], ['dose'], [], None, r"result columns must be present in source_df: \['Res: dose'\]"),
    (['dose', 'dose', 'Res: dose'], ['dose'], [], None, r"Please remove duplicate column names: \['dose'\]"),
    (['raw_text', 'dose'], ['dose'], ['Res: dose'], lambda row, i, raw_text_column_name: ({'dose': 'x'}, {}),
     r"have no result column to score: \['dose'\]"),
], ids=['missing field', 'missing result column', 'duplicate columns', 'result column dropped'])
def test_validate_source_without_rows_still_reports_mistakes(columns, fields, drop_columns, structure_callback, message):
    """The checks on columns and fields do not depend on the source having rows."""
    with pytest.raises(ValueError, match=message):
        v.validate(pd.DataFrame(columns=columns), fields, structure_callback, drop_columns=drop_columns)


def test_compare_results_all_and_get_metrics_without_rows():
    """Called directly: compare_results_all keeps the input columns and adds those of a
    scored field, a field without a 'Res: ' column is left as it is, and get_metrics
    aggregates either frame."""
    res_df = v.compare_results_all(_no_rows(['note', 'dose', 'Res: dose', 'site']), ['dose', 'site'])

    assert len(res_df) == 0
    assert list(res_df.columns) == ['note', 'site', 'dose', 'Res: dose'] + _SCALAR_COLUMNS
    assert v.get_metrics(res_df, ['dose', 'site']).to_csv(index=False).splitlines() == [
        'field,labeled cases,field-present cases,TN,cor,inc,mis,spu',
        'exceptions,0,,,,,,',
        'dose,0,0.0,0.0,0.0,0.0,0.0,0.0',
        'site,0,0.0,,,,,',
    ]
    assert v.get_metrics(_no_rows(), ['dose']).to_csv(index=False).splitlines() == [
        'field,labeled cases,field-present cases',
        'exceptions,0,',
        'dose,0,0.0',
    ]
