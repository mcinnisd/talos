# Project agent instructions

## Done means
- Tests pass. There is no test suite yet; the current check is `python weeks/01_kinematics/fk_check.py` with `SO101_URDF` set (exit 0).
- No stubs/placeholders left for the scoped task.
- Summary ends with: Blocked on me / Changed / Found.

## Keep going vs stop
When a step doesn't need my input, keep going. Put status notes in the same message as your next action.
Stop and ask only when you can't continue without me, or before anything destructive: deleting data, force-pushing, changing secrets, or touching anything outside this repository.

## Long runs
Keep a checklist in TASKS.md. Tick items when done; add new findings there. A progress update is not completion while TASKS.md still has open items.

## Settled answers
Once you have answered something, treat that answer as done. Don't re-litigate earlier answers unless I ask or point out a problem.

## Scope
Do only what I asked. Don't expand into refactors, renames, or dependency upgrades unless required for the stated done criteria.

## Evidence
For every finding in an audit: file path, why it matters, severity (block / should-fix / nit), and how to verify. Mark anything you could not confirm and where you looked.

## Don't
- Don't ask to reveal internal chain-of-thought.
- Don't end a turn with "want me to continue?" while work remains — continue or state a real blocker.
