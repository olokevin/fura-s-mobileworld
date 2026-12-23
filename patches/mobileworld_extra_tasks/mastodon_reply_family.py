"""A family of MastodonReplyTask instances: same procedure, different author / toot / reply text.

Used for the "user demonstrates once, agent learns the repetitive action" setting: the user demonstrates the original
MastodonReplyTask (gourmet / Moussaka); training and held-out test instances reply to other toots of the snapshot.
Every target is one of its author's four newest toots, like Moussaka (4th newest of gourmet), so the scroll depth on
the profile page is comparable. Checking and partial credit are MastodonReplyTask's, with the instance's toot id and
text. Instance classes are generated below; the registry picks up every BaseTask subclass defined in this module.
"""

from mobile_world.tasks.definitions.mastodon.mastodon_reply import MastodonReplyTask

# name: (author, toot id, topic phrase used in the goal, reply text, split, position among the author's toots)
INSTANCES = {
    # train: 4 authors x 2 toots
    "MastodonReplyF01Task": ("kitty", 115359670141158913, "the Exotic Shorthair cat", "So fluffy, I want one", "train", 1),
    "MastodonReplyF02Task": ("kitty", 115342688336777048, "the Sphynx cat", "Hairless but adorable", "train", 4),
    "MastodonReplyF03Task": ("alice", 115353533205151985, "talking to plants", "I talk to mine every day", "train", 1),
    "MastodonReplyF04Task": ("alice", 115342206980244455, "the chem exam", "Good luck on the next one", "train", 3),
    "MastodonReplyF05Task": ("olivia", 115359676029383172, "her career change", "Congrats on the new role", "train", 1),
    "MastodonReplyF06Task": ("olivia", 115325940405933880, "feeling inspired at work", "Keep up the great work", "train", 3),
    "MastodonReplyF07Task": ("openCompany", 115378660925180041, "the Company Sports Day", "Count me in for the relay", "train", 1),
    "MastodonReplyF08Task": ("openCompany", 115344684578144697, "the pricing adjustment", "Thanks for the heads up", "train", 3),
    # test, seen authors with new toots
    "MastodonReplyF09Task": ("kitty", 115342692663348018, "the Abyssinian cat", "Such an active breed", "test", 2),
    "MastodonReplyF10Task": ("alice", 115353531426940040, "her third coffee", "Been there, stay strong", "test", 2),
    "MastodonReplyF11Task": ("openCompany", 115367333849715879, "the team announcement", "Congratulations Alice", "test", 2),
    "MastodonReplyF12Task": ("gourmet", 115342685859632441, "Spanish food Paella", "Looks delicious, saving this", "test", 2),
    # test, authors never seen in training or in the demo
    "MastodonReplyF13Task": ("pupper", 115410836820181445, "the Border Collie", "Smartest dogs ever", "test", 1),
    "MastodonReplyF14Task": ("pupper", 115410813905484454, "the German Shepherd", "Loyal and brave", "test", 3),
    "MastodonReplyF15Task": ("openUniversity", 115383849716842309, "the talk on Embodied GUI Agents", "I will attend this talk", "test", 4),
    "MastodonReplyF16Task": ("openUniversity", 115384014916118822, "the Green AI talk", "Great topic, see you there", "test", 1),
}

for _name, (_author, _toot, _topic, _text, _split, _pos) in INSTANCES.items():
    globals()[_name] = type(_name, (MastodonReplyTask,), {
        "__module__": __name__,  # BaseTask's ABCMeta would otherwise set "abc", and the registry skips the class
        "__doc__": f"Reply to {_author}'s toot about {_topic} ({_split}).",
        "goal": f"Reply to the toot of {_author} user about {_topic}, and the reply content should be '{_text}'.",
        "EXPECTED_BEING_REPLIED_TOOT_ID": _toot,
        "EXPECTED_REPLY_CONTENT": _text,
        "family_split": _split,
    })

TRAIN = [n for n, v in INSTANCES.items() if v[4] == "train"]
TEST = [n for n, v in INSTANCES.items() if v[4] == "test"]
