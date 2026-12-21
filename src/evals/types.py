"""Field types shared by the eval suites' answer schemas."""

import os
from datetime import date
from typing import Annotated

from pydantic import Field

# The format a date answer must take, stated in the schema every framework receives.
# Without it, Luna wrote dates as the contracts do ("15 September 2024"): rejected
# without strict mode, and with garbled years (1509-09-15) under it
# (docs/evals_work_2026-11-26.md). No example date: with "e.g. 2025-02-16" the agent
# answered as if that were today, before an amendment dated April 2025 took effect.
#
# EVAL_DATE_EXAMPLE=on puts the example back, for a run that checks the finding on
# another model (work plan Part 3, step 10). Read at import, so set it in the shell.
_DATE_EXAMPLE = ", e.g. 2025-02-16" if os.environ.get("EVAL_DATE_EXAMPLE") == "on" else ""
IsoDate = Annotated[date, Field(description=f"ISO date, YYYY-MM-DD{_DATE_EXAMPLE}")]
