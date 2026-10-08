"""Print the authenticated account's GPU/TPU quota and its refresh time.

    $env:KAGGLE_API_TOKEN = <nancy token>; python tools/kaggle_quota.py
"""
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest

api = KaggleApi()
api.authenticate()
with api.build_kaggle_client() as kaggle:
    resp = kaggle.kernels.kernels_api_client.get_accelerator_quota_statistics(ApiGetAcceleratorQuotaStatisticsRequest())
print(resp.to_json() if hasattr(resp, "to_json") else resp)
