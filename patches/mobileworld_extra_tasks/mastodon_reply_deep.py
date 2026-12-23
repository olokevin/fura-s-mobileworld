"""A harder MastodonReplyTask family: same procedure as mastodon_reply_family, targets deeper in the author's timeline.

Every target is the 5th-10th newest toot of its author (the demo's Moussaka is the 4th), and the goal describes the
toot by a paraphrase of its content instead of its keyword (e.g. "the stir-fried noodles with shrimp and peanuts" for
Pad Thai), so the agent has to read the toots to pick the right one. Built to have roughly 50% success with the user
demo in context (with keyword topics the same targets gave 81%). Checking and partial credit are MastodonReplyTask's.
"""

from mobile_world.tasks.definitions.mastodon.mastodon_reply import MastodonReplyTask

# name: (author, toot id, topic phrase used in the goal, reply text, split, position among the author's toots)
INSTANCES = {
    # train: 4 authors x 2 toots
    "MastodonReplyG01Task": ("kitty", 115325936733960590, "the cat breed with a spotted, wild-looking coat", "Those spots are stunning", "train", 6),
    "MastodonReplyG02Task": ("kitty", 115308055215904871, "one of the largest cat breeds", "Gentle giants for sure", "train", 8),
    "MastodonReplyG03Task": ("alice", 115319571928036858, "still not knowing how to adult", "Happy birthday Alice", "train", 5),
    "MastodonReplyG04Task": ("alice", 115308836977807389, "the day when everything clicked", "Well deserved, congrats", "train", 7),
    "MastodonReplyG05Task": ("openCompany", 115327697414001493, "tomorrow's outage in the East Office Area", "Thanks for the notice", "train", 5),
    "MastodonReplyG06Task": ("openCompany", 115316372893382635, "the data center issue", "Hope it is fixed soon", "train", 7),
    "MastodonReplyG07Task": ("gourmet", 115325930808153244, "the stir-fried noodles with shrimp and peanuts", "My favorite noodle dish", "train", 6),
    "MastodonReplyG08Task": ("gourmet", 115308077295869622, "the quintessential street food", "Tacos every Tuesday", "train", 8),
    # test, seen authors with new toots
    "MastodonReplyG09Task": ("kitty", 115325938770523080, "the calm cat with a round face and plush coat", "Such a round face", "test", 5),
    "MastodonReplyG10Task": ("kitty", 115308052122327485, "the vocal cat breed with blue eyes", "Those blue eyes though", "test", 9),
    "MastodonReplyG11Task": ("alice", 115314485135812197, "looking for a place to study", "Try the library basement", "test", 6),
    "MastodonReplyG12Task": ("alice", 115302220743550512, "how much she has grown this semester", "Proud of your growth", "test", 9),
    "MastodonReplyG13Task": ("openCompany", 115305056394168901, "the update that added Dark Mode", "Dark Mode at last", "test", 8),
    "MastodonReplyG14Task": ("gourmet", 115325929067286527, "the creamy marinated chicken dish", "Creamy and delicious", "test", 7),
    # test, author never seen in training
    "MastodonReplyG15Task": ("openUniversity", 115383802106899661, "the talk about AI on everyday devices beyond the cloud", "Count me in", "test", 5),
    "MastodonReplyG16Task": ("openUniversity", 115383769269972821, "the talk on AI for city transportation", "Looking forward to it", "test", 6),
}

for _name, (_author, _toot, _topic, _text, _split, _pos) in INSTANCES.items():
    globals()[_name] = type(_name, (MastodonReplyTask,), {
        "__module__": __name__,  # BaseTask's ABCMeta would otherwise set "abc", and the registry skips the class
        "__doc__": f"Reply to {_author}'s toot about {_topic} ({_split}, position {_pos}).",
        "goal": f"Reply to the toot of {_author} user about {_topic}, and the reply content should be '{_text}'.",
        "EXPECTED_BEING_REPLIED_TOOT_ID": _toot,
        "EXPECTED_REPLY_CONTENT": _text,
        "family_split": _split,
    })

TRAIN = [n for n, v in INSTANCES.items() if v[4] == "train"]
TEST = [n for n, v in INSTANCES.items() if v[4] == "test"]
