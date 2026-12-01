import pytest
from crm.analysis import describe

def test_descriptive_statistics():
    assert describe([1,3])==dict(n=2,mean=2.,minimum=1.,maximum=3.,sample_sd=2**.5)
    assert describe([2,2,2])['sample_sd']==0
    for x in ([],[1,float('nan')]):
        with pytest.raises(ValueError): describe(x)
