"""The free public beta: the four things to change are all here.

Nothing in the addon is ever locked by these. Before the date the panel says the beta is free until then; after it,
the panel says the beta has ended and (if GET_URL is set) offers the current version. An old build keeps working."""
import datetime

BETA = True                                   # False for a normal release: the beta line disappears
BETA_UNTIL = datetime.date(2027, 1, 31)       # last day of the free beta
FEEDBACK_URL = ""                             # where testers send feedback (a form, a Discord, a mailto:...); "" hides the button
GET_URL = ""                                  # where the current version lives; "" hides the button


def state(today=None):
    """(headline, detail, ended) for the panel, or None when this is not a beta build."""
    if not BETA:
        return None
    today = today or datetime.date.today()
    day = "%d %s %d" % (BETA_UNTIL.day, BETA_UNTIL.strftime("%B"), BETA_UNTIL.year)
    if today <= BETA_UNTIL:
        left = (BETA_UNTIL - today).days
        tail = "last day today" if left == 0 else "1 day left" if left == 1 else "%d days left" % left
        return "Free public beta until %s" % day, tail if left <= 14 else "", False
    return "The free beta ended on %s" % day, "This build still works. It gets no more updates.", True
