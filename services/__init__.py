"""
Utility services for the RenewOpt backend.

This package contains small, focused modules that sit on top of the
core dataset/model logic in ``model.py`` and expose higher‑level
analytics:

- ``scoring``: explainable suitability scores and human‑readable reasons
- ``seasonal_analysis``: cached seasonal resource profiles
- ``generation_calc``: adjustable energy generation estimates

Keeping these concerns in a separate package helps keep ``model.py``
lightweight and allows the Flask routes in ``app.py`` to remain thin.
"""

