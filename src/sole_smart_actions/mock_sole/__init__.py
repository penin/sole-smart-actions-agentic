"""Mock Sole backend (synthetic data, deterministic services). Never connects to a production system."""

from .bank import (BILL_PAYMENT, TRANSFER, CustomerContext, MockSoleBank, SoleError,  # noqa: F401
                   load_bank_config)
