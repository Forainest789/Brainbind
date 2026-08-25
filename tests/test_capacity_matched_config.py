from tools.audit_capacity_match import count_backbone_parameters


def test_fmri_s4_capacity_matches_original_joint_dual():
    matched = count_backbone_parameters(
        "v1_infonce_cinebrain_fmri_s4_capacity_matched_omni"
    )
    reference = count_backbone_parameters("v1_infonce_cinebrain_jdual_omni")

    assert matched == 293_834_457
    assert reference == 293_835_134
    assert abs(matched - reference) / reference <= 0.0001
