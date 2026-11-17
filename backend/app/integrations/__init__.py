"""Integration boundary between the API layer and teammates' modules.

Each integration has:
  * an abstract service class + data contracts  (``<kind>/base.py``)
  * a clearly labelled mock implementation      (``<kind>/mock.py``)
  * a "disabled" implementation that raises IntegrationUnavailableError

Real implementations are plugged in via environment variables, see ``registry.py`` and
``docs/INTEGRATION_GUIDE.md``. API routers never import a concrete implementation.
"""
