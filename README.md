# enhanced-simulation-hardware-abstraction-framework

Simulation and design-study code: digital-twin components, a hardware-in-the-loop abstraction layer, multi-physics coupling models, and several design studies (hull and nanolattice concepts, crew-vessel and unmanned-probe models, and virtual-lab helpers).

This is research software. Most outputs are simulation or design-study results under stated assumptions. Nothing here has been built, tested against hardware, or reviewed for safety. Some JSON and Markdown files in the repo are historical status summaries; they are not verified results.

## Layout

| Area | Location | Notes |
|---|---|---|
| Digital twin | `src/digital_twin/` | Field-evolution and state-estimation components |
| Hardware abstraction | `src/hardware_abstraction/` | Interface layer for simulated hardware-in-the-loop use |
| Multi-physics | `src/multi_physics/` | Coupling models across domains |
| Metamaterial fusion | `src/metamaterial_fusion/` | Sensor-fusion components |
| Core framework | `src/enhanced_simulation_framework.py` | `EnhancedSimulationFramework` class and `FrameworkConfig` |
| Design studies | `src/*vessel*`, `src/*probe*`, `src/*hull*`, `src/*nanolattice*`, `src/*graphene*` | Concept-level models; see the caveats below |
| Integration | `integration/` | Cross-repository interface code |
| Uncertainty quantification | `uq_resolution/` | UQ scripts and their tests |
| Tests | `tests/` | Pytest suite |

## Setup

```bash
pip install -r requirements.txt
```

## Running

```bash
# Test suite
pytest tests/

# Minimal demo
python tools/minimal_demo.py

# Run the core simulation class
python -c "from src.enhanced_simulation_framework import EnhancedSimulationFramework; \
print(EnhancedSimulationFramework().run_enhanced_simulation().keys())"
```

## Caveats

- The hull, nanolattice, crew-vessel and unmanned-probe modules are design studies. Their outputs depend on the assumed parameters and are not engineering specifications.
- The hardware abstraction layer does not connect to real instruments unless you add that connection yourself.
- Precision and uncertainty figures in `docs/` and the JSON result files come from the author's runs. Reproduce them before citing them.

## Licence

See [LICENSE](LICENSE).
