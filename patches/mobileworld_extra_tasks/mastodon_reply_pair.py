"""Two replies per task: the demonstrated MastodonReplyTask procedure done twice in one episode.

Built for the aligned setting at roughly 50% success with the user demo in context. Single deep-toot replies with
paraphrased topics (mastodon_reply_deep, 5th-10th newest toot of the author, described by content instead of keyword)
gave 73%; two of them in a row should land near 0.73^2. Every task pairs two of those toots (usually of different
authors); the train pairs use the deep family's train toots and the test pairs its test toots, each toot in two pairs.

Checking: the agent's toots posted after initialization (newest 10 of user `test`) must include a reply to each target
toot that contains its text. Partial credit, the mean of three parts: new toots posted (up to 2), targets replied to,
and targets replied to with the right text (each counted out of 2).
"""

import time

from loguru import logger

from mobile_world.runtime.app_helpers import mastodon
from mobile_world.runtime.controller import AndroidController
from mobile_world.tasks.base import BaseTask
from mobile_world.tasks.definitions.mastodon.mastodon_reply_deep import INSTANCES as DEEP


class MastodonReplyPairTask(BaseTask):
    """Base class; the instances below set TARGETS = [(toot id, reply text), (toot id, reply text)]."""

    goal = ""
    EXPECTED_USERNAME = "test"
    TARGETS: list = []

    task_tags = {"lang-en"}
    app_names = {"Mastodon"}

    def initialize_task_hook(self, controller: AndroidController) -> bool:
        try:
            mastodon.start_mastodon_backend()
        except Exception as e:
            logger.error(f"Failed to start Mastodon backend: {e}")
            return False
        try:
            prev = mastodon.get_latest_toots_by_username(self.EXPECTED_USERNAME, limit=1)
            self._baseline_toot_id = prev[0].get("id") if prev else 0
        except Exception as e:
            logger.warning(f"Could not read baseline toot: {e}")
            self._baseline_toot_id = 0
        return True

    def is_successful(self, controller: AndroidController) -> float | tuple[float, str]:
        self._check_is_initialized()
        assert mastodon.is_mastodon_healthy()
        time.sleep(2)  # wait for the replies to be posted
        toots = mastodon.get_latest_toots_by_username(self.EXPECTED_USERNAME, limit=10) or []
        base = getattr(self, "_baseline_toot_id", 0) or 0
        new = [t for t in toots if (t.get("id") or 0) > base]
        hit, content = 0, 0
        for toot_id, text in self.TARGETS:
            replies = [t for t in new if t.get("in_reply_to_id") == toot_id]
            hit += bool(replies)
            content += any(text.lower() in (t.get("text") or "").lower() for t in replies)
        n = len(self.TARGETS) or 1
        partial = (min(len(new), n) / n + hit / n + content / n) / 3
        report = f"partial={partial:.3f} new_toots={len(new)} replied={hit}/{n} content={content}/{n}"
        if content == n:
            return 1.0, f"success | {report}"
        return 0.0, f"{content}/{n} targets replied with the right text | {report}"

    def tear_down(self, controller: AndroidController) -> bool:
        super().tear_down(controller)
        return True


def _clause(g: str) -> str:
    author, _, topic, text, _, _ = DEEP[f"MastodonReply{g}Task"]
    return f"the toot of {author} user about {topic}, and the reply content should be '{text}'"


# name: (first deep toot, second deep toot, split)
PAIRS = {
    "MastodonReplyH01Task": ("G01", "G03", "train"),
    "MastodonReplyH02Task": ("G02", "G05", "train"),
    "MastodonReplyH03Task": ("G04", "G07", "train"),
    "MastodonReplyH04Task": ("G06", "G08", "train"),
    "MastodonReplyH05Task": ("G03", "G06", "train"),
    "MastodonReplyH06Task": ("G05", "G08", "train"),
    "MastodonReplyH07Task": ("G07", "G02", "train"),
    "MastodonReplyH08Task": ("G04", "G01", "train"),
    "MastodonReplyH09Task": ("G09", "G11", "test"),
    "MastodonReplyH10Task": ("G10", "G13", "test"),
    "MastodonReplyH11Task": ("G12", "G14", "test"),
    "MastodonReplyH12Task": ("G15", "G09", "test"),
    "MastodonReplyH13Task": ("G16", "G10", "test"),
    "MastodonReplyH14Task": ("G11", "G14", "test"),
    "MastodonReplyH15Task": ("G13", "G16", "test"),
    "MastodonReplyH16Task": ("G12", "G15", "test"),
}

for _name, (_a, _b, _split) in PAIRS.items():
    globals()[_name] = type(_name, (MastodonReplyPairTask,), {
        "__module__": __name__,  # BaseTask's ABCMeta would otherwise set "abc", and the registry skips the class
        "__doc__": f"Two replies: deep toots {_a} and {_b} ({_split}).",
        "goal": f"Reply to {_clause(_a)}. Then reply to {_clause(_b)}.",
        "TARGETS": [(DEEP[f"MastodonReply{g}Task"][1], DEEP[f"MastodonReply{g}Task"][3]) for g in (_a, _b)],
        "family_split": _split,
    })

TRAIN = [n for n, v in PAIRS.items() if v[2] == "train"]
TEST = [n for n, v in PAIRS.items() if v[2] == "test"]
