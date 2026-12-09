from moelab.train import PRICE_PER_HOUR


def test_h200_priced_and_above_h100():
    assert PRICE_PER_HOUR['NVIDIA H200'] == 4.99
    assert PRICE_PER_HOUR['NVIDIA H200'] > PRICE_PER_HOUR['NVIDIA H100 80GB HBM3']


def test_existing_prices_unchanged():
    assert PRICE_PER_HOUR['NVIDIA H100 80GB HBM3'] == 3.95
    assert PRICE_PER_HOUR['NVIDIA A100-SXM4-80GB'] == 2.50
