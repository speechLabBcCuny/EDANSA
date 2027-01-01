import pytest
from edansa import taxoutils

test_data_megan_excell_row2yaml_code = [
    (
        {
            'Anthro/Bio': '',
            'Category': 'Bug',
            'Specific Category': '',
        },
        'V1',
        '1.3.0',
    ),
    (
        {
            'Anthro/Bio': 'TEST',
            'Category': 'BUg',
            'Specific Category': '',
        },
        'V1',
        '1.3.0',
    ),
    (
        {
            'Anthro/Bio': 'antH',
            'Category': '',
            'Specific Category': '',
        },
        'V1',
        '0.0.0',
    ),
]


@pytest.mark.parametrize('row,version, expected_output',
                         test_data_megan_excell_row2yaml_code)
def test_megan_excell_row2yaml_code(row, expected_output, version):
    output = taxoutils.megan_excell_row2yaml_code(row, version=version)

    assert expected_output == output


testv2_data_megan_excell_row2yaml_code = [
    (
        {
            'Anthro/Bio': '',
            'Category': 'Bug',
            'Specific Category': '',
        },
        'V2',
        [],
    ),
    (
        {
            'bird': '1',
        },
        'V2',
        ['1.1.0'],
    ),
    (
        {
            'Bio': 1,
            'bird': '1',
            'flare': '0',
        },
        'V2',
        [
            '1.0.0',
            '1.1.0',
        ],
    ),
]


# testing version 2 of the same function
@pytest.mark.parametrize('row,version, expected_output',
                         testv2_data_megan_excell_row2yaml_code)
def testv2_megan_excell_row2yaml_code(row, expected_output, version):
    output = taxoutils.megan_excell_row2yaml_code(row, version=version)

    assert expected_output == output


def test_flat_bird_export_ids_have_general_label_parents():
    # Check numeric export IDs independently of the name-based mapping.
    groups = {
        '1.1.7': [0, 7, 15, 24, 41, 42],  # ducks, geese and swans
        '1.1.10': [1, 2, 5, 12, 13, 14, 17, 18, 19, 20, 22, 23, 25, 26,
                   29, 34, 35, 38, 39, 40, 44, 45],  # songbirds
        '1.1.8': [3, 31],  # grouse
        '1.1.12': [4, 16, 21],  # corvids
        '1.1.2': [6, 8, 10, 11, 27, 28, 30, 33, 36, 37],  # shorebirds
        '1.1.5': [9, 43],  # seabirds
        '1.1.11': [32],  # cranes
    }
    expected = {
        f'4.1.10.{index}': group
        for group, indices in groups.items() for index in indices
    }
    assert set(expected) == {
        code for code in taxoutils.EXCELL_NAMES2TAXO_CODE.values()
        if code.startswith('4.1.10.')
    }

    for species_code, group_code in expected.items():
        assert taxoutils.find_upper_taxo(species_code) == group_code
        assert taxoutils.get_root_taxos(species_code) == [
            group_code, '1.1.0', '1.0.0'
        ]


def test_unknown_and_wildcard_flat_ids_keep_numeric_parent_behavior():
    assert taxoutils.find_upper_taxo('4.1.10.999') == '4.1.10.0'
    assert taxoutils.find_upper_taxo('4.1.10.X') == '4.1.0.0'
    assert taxoutils.get_root_taxos('4.1.10.999') == [
        '4.1.10.0', '4.1.0.0', '4.0.0.0'
    ]
    assert taxoutils.get_root_taxos('4.1.10.X') == [
        '4.1.0.0', '4.0.0.0'
    ]


def test_non_flat_taxonomy_parents_are_unchanged():
    assert taxoutils.get_root_taxos('1.1.1') == ['1.1.0', '1.0.0']
    assert taxoutils.get_root_taxos('0.2.3') == ['0.2.0', '0.0.0']
