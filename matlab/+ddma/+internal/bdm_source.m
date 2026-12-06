function loc = bdm_source(method)
%BDM_SOURCE Thesis location of a bounded-derivative approach (internal; as in Python).
switch method
    case 'two_matrix', loc = 'Sec. 3.1.1, Prop. 9';
    case 'all_matrix', loc = 'Sec. 3.1.1, Prop. 9, Remark 5';
    case 'lin_mono', loc = 'Sec. 3.1.1, Prop. 9, Remark 5, eqs. (3.6)-(3.7)';
    case 'growth', loc = 'Sec. 3.1.2, Prop. 10, Prop. 11, eqs. (3.26)-(3.27)';
    case 'lin_growth', loc = 'Sec. 3.1.2, Prop. 10, Prop. 11, eqs. (3.24)-(3.25)';
    otherwise, loc = 'Sec. 3.1';
end
end
