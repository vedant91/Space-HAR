"""An experiment that somebody speaks: what each sentence does to it and what the program says to that."""
import pytest

from gui.console import Console
from gui.dictation import Dictation


@pytest.fixture
def make(tmp_path):
    def make(**form):
        return Dictation(form, Console(file=tmp_path / "settings.json", projects=tmp_path / "projects").save)
    return make


def steps(spoken):
    return [s["name"] for s in spoken.draft["steps"]]


def test_every_sentence_becomes_a_step_and_is_repeated(make):
    spoken = make()
    assert spoken.hear("Open the main box.") == "Step 1. Open the main box."
    assert spoken.hear("Verify the seal is intact") == "Step 2. Verify the seal is intact. The crew confirms it."
    assert spoken.hear("close the valve and wait for 10 seconds,") == "Step 3. Close the valve and wait for 10 seconds. The crew confirms it."
    assert spoken.draft == {"name": "", "file": None, "steps": [{"name": "Open the main box", "help": "", "crew": False}, {"name": "Verify the seal is intact", "help": "", "crew": True},
                                                    {"name": "Close the valve and wait for 10 seconds", "help": "", "crew": True}],
                              "heard": "close the valve and wait for 10 seconds,", "answer": "Step 3. Close the valve and wait for 10 seconds. The crew confirms it."}


@pytest.mark.parametrize("heard, meant", [
    ("He examined the red box.", ["Examine the red box"]),                       # as the recogniser wrote it down
    ("Fick up the red box", ["Pick up the red box"]),
    ("Please the red box", ["Place the red box"]),
    ("Fake up the red box", ["Pick up the red box"]),
    ("Examined a yellow box.", ["Examine the yellow box"]),
    ("Opened the main box.", ["Open the main box"]),
    ("inspect the yellow box", ["Examine the yellow box"]),
    ("Please open the main box.", ["Open the main box"]),
    ("And then pick up the yellow box.", ["Pick up the yellow box"]),
    ("Open the main box, pick up the red box, examine the red box,", ["Open the main box", "Pick up the red box", "Examine the red box"]),      # in one breath
    ("Open the main box. Verify the seal. Close it.", ["Open the main box", "Verify the seal", "Close it"]),
    ("Close the main box.", ["Close the main box"]),                             # not "Open", which looks much the same
    ("Take the red box", ["Take the red box"]),
    ("Replace the red box.", ["Replace the red box"]),                           # another action, though it looks like "place"
    ("He replaced the red box.", ["He replaced the red box"]),
    ("Pack the yellow box", ["Pack the yellow box"]),
    ("Reopen the main box", ["Reopen the main box"]),
    ("Step to the left side.", ["Step to the left side"]),                       # not step 2
    ("Clean up the red box", ["Clean up the red box"]),
    ("Check the red box for cracks", ["Check the red box for cracks"]),
    ("Right down the temperature.", ["Write down the temperature"]),             # nobody would hear that it was taken wrongly
    ("Pick up the red box and the yellow box", ["Pick up the red box and the yellow box"]),
    ("Pick up the red box and throw it", ["Pick up the red box and throw it"])])
def test_what_the_camera_knows_is_understood_and_nothing_else_is_changed(make, heard, meant):
    spoken = make(steps=["Wear gloves", "Breathe"])
    spoken.hear(heard)
    assert steps(spoken) == ["Wear gloves", "Breathe", *meant]


@pytest.mark.parametrize("heard", ["Name, fluid sample.", "Name: fluid sample", "Name fluid sample.", "The name is fluid sample.", "Call it fluid sample"])
def test_the_name(make, heard):
    spoken = make(name="Old", steps=["Verify the label"])
    assert spoken.hear(heard) == "The name is Fluid sample." and spoken.draft["name"] == "Fluid sample" and len(steps(spoken)) == 1


def test_the_program_asks_for_a_name_that_is_missing(make):
    spoken = make()
    assert spoken.begin() == "What is the name of the experiment?" == spoken.draft["answer"]           # the voice may be off
    assert spoken.hear("Fluid sample.") == "The name is Fluid sample. Say one step after the other."
    assert make(name="Fluid sample").begin() == "Say one step after the other."
    other = make()
    other.begin()
    assert other.hear("Stop listening.") == "Check the steps on the page and save them." and not other.draft["name"]        # an order stays one


@pytest.fixture
def three(make):
    return make(name="Seal check", steps=["Open the main box", "Verify the seal", "Pick up the red box"], help=["", "It is on the left.", ""])


def test_steps_are_changed_and_removed_by_their_number(three):
    assert three.hear("Change step two to close the lid.") == "Step 2 is now: Close the lid. The crew confirms it."
    assert steps(three) == ["Open the main box", "Close the lid", "Pick up the red box"]
    assert three.draft["steps"][1]["help"] == ""          # it was about the old step
    assert three.hear("Step 3: examine the red box") == "Step 3 is now: Examine the red box."
    assert three.hear("Step four, place the red box.") == "Step 4. Place the red box."
    assert three.hear("Remove step 1.") == "Step 1 is removed. There are 3 steps." and steps(three)[0] == "Close the lid"
    assert three.hear("Delete the last step") == "Step 3 is removed. There are 2 steps."
    assert three.hear("Remove step seven.") == "There is no step 7. There are 2 steps." and len(steps(three)) == 2
    assert three.hear("Remove step.") == "Say the number of the step." and three.hear("Never mind.") == "Say the number of the step."
    assert three.hear("Three.") == "There is no step 3. There are 2 steps." and len(steps(three)) == 2
    assert three.hear("Change step nine to close the lid") == "There is no step 9. There are 2 steps."


def test_the_last_change_is_taken_back(three):
    three.hear("Remove step 1.")
    three.hear("Name, something else.")
    assert three.hear("Undo.") == "Undone." and three.draft["name"] == "Seal check" and len(steps(three)) == 2
    assert three.hear("Andu,") == "Undone." and len(steps(three)) == 3                               # how it is heard from Indian speakers
    assert three.hear("Undo that.") == "There is nothing to undo."
    for words in ("That was wrong.", "That's wrong.", "Take it back.", "Cancel that.", "Delete that."):
        three.hear("Remove step 1.")
        assert three.hear(words) == "Undone." and len(steps(three)) == 3


def test_a_name_that_was_heard_wrongly_is_asked_for_again(make):
    """Else the name, said once more, would become a step."""
    spoken = make()
    spoken.begin()
    spoken.hear("See you check.")
    assert spoken.hear("That was wrong.") == "Undone. What is the name of the experiment?"
    assert spoken.hear("Seal check.") == "The name is Seal check. Say one step after the other." and not steps(spoken)


def test_help_for_a_step(three):
    assert three.hear("Help for step 3 turn the box slowly") == "Help for step 3: Turn the box slowly."
    assert [s["help"] for s in three.draft["steps"]] == ["", "It is on the left.", "Turn the box slowly."]
    assert three.hear("Help for step five, hurry up.") == "There is no step 5. There are 3 steps."
    assert three.hear("Health for step 2 the seal is red") == "Help for step 2: The seal is red."            # how it is heard now and then


def test_help_tells_what_can_be_said(three):
    assert "Remove step 2" in three.hear("Help.") and "Save" in three.hear("Monitor, help.") and len(steps(three)) == 3


def test_an_order_may_begin_with_the_word_for_the_run(three):
    assert three.hear("Monitor, remove step 1.") == "Step 1 is removed. There are 2 steps."
    three.hear("Monitor the temperature for 10 minutes.")
    assert steps(three)[-1] == "Monitor the temperature for 10 minutes"                          # a step, not an order


def test_what_is_said_after_a_pause_still_belongs_to_it(three):
    assert three.hear("Name.") == "What is the name of the experiment?" and three.hear("Fluid sample.") == "The name is Fluid sample."
    assert three.hear("Help for step one.") == "Say the help for step 1." and three.hear("Lift the lid.") == "Help for step 1: Lift the lid."
    assert three.hear("Change step one to") == "Say the new step 1." and three.hear("Close the lid.") == "Step 1 is now: Close the lid. The crew confirms it."
    three.hear("Verify the label.")
    assert steps(three) == ["Close the lid", "Verify the seal", "Pick up the red box", "Verify the label"]


def test_sentences_in_one_line_count_one_by_one(three):
    """The recogniser writes them so when the pause between them is short."""
    assert three.hear("Remove step 1. Close the lid.") == "Step 1 is removed. There are 2 steps. Step 3. Close the lid. The crew confirms it."
    assert three.hear("That was wrong. Verify the label.") == "Undone. Step 3. Verify the label. The crew confirms it."
    assert three.hear("Undo.") == "Undone." and steps(three) == ["Verify the seal", "Pick up the red box"]                 # one at a time
    assert three.hear("The name is label check. Open the lid. Close it.").startswith("The name is Label check. Step 3. Open the lid.")
    assert three.hear("Change step 3 to lift the lid. Step 4: shut it.").endswith("Step 4 is now: Shut it. The crew confirms it.")
    assert three.hear("Help for step 3, use both hands. Then wait.") == "Help for step 3: Use both hands. Then wait."      # but a help text goes on
    three.hear("Help for step 4.")
    assert three.hear("Push it. Then wait.") == "Help for step 4: Push it. Then wait."
    assert three.hear("Wait a minute. Save the experiment. Thank you.") == "Step 5. Wait a minute. The crew confirms it. Label check is saved. It has 5 steps."
    assert three.over and steps(three) == ["Verify the seal", "Pick up the red box", "Lift the lid", "Shut it", "Wait a minute"]


def test_a_word_that_sounds_like_save_saves_only_on_a_line_of_its_own(three):
    """The recogniser writes "Seal check" as "C. J.". It must not save the experiment, and it may be a step."""
    assert three.hear("C. J.") == "Step 4. C. The crew confirms it. Step 5. J. The crew confirms it." and not three.over
    assert three.hear("Close the lid. See.").endswith("Step 7. See. The crew confirms it.") and not three.over
    assert three.hear("Savvy.") == "Step 8. Savvy. The crew confirms it."
    assert three.hear("Close the lid. Save.") == "Step 9. Close the lid. The crew confirms it. Seal check is saved. It has 9 steps." and three.over


def test_a_question_that_the_same_line_answers_is_not_asked(make):
    spoken = make()
    spoken.begin()
    assert spoken.hear("Seal check. Open the main box.") == "The name is Seal check. Say one step after the other. Step 1. Open the main box."
    assert spoken.hear("Name. Label check.") == "The name is Label check."


def test_a_step_may_follow_its_number_after_a_pause(make):
    """The program says nothing in between, or it would not hear the rest."""
    spoken = make(name="Seal check")
    assert spoken.hear("Step one.") == "" and spoken.hear("Open the main box.") == "Step 1. Open the main box."
    assert spoken.hear("Step 2. Pick up the red box. Step 3. Close the lid.") == "Step 2. Pick up the red box. Step 3. Close the lid. The crew confirms it."
    assert spoken.hear("Step 1") == "" and spoken.hear("Lift the lid.") == "Step 1 is now: Lift the lid. The crew confirms it."
    assert spoken.hear("Step 3") == "" == spoken.hear("Step to") and spoken.hear("Wait.").startswith("Step 2 is now: Wait.")                 # another one


def test_nothing_that_was_said_for_a_step_is_dropped(three):
    assert three.hear("Change step 2 to pick up the red box and examine the red box.") == "Step 2 is now: Pick up the red box and examine the red box. The crew confirms it."


@pytest.mark.parametrize("words", ["Please remove step 1.", "Remove step 1, please.", "Monitor, please remove step one."])
def test_an_order_may_be_polite(three, words):
    assert three.hear(words) == "Step 1 is removed. There are 2 steps."


def test_the_number_may_follow_after_a_pause(three):
    three.hear("Remove step")
    assert three.hear("Step two.") == "Step 2 is removed. There are 2 steps."
    three.hear("Remove step")
    assert three.hear("1") == "Step 1 is removed. There is 1 step."


@pytest.mark.parametrize("words", ["Save.", "Say,", "See.", "C..", "That is all.", "That's it.", "Finish.", "I am finished.", "We're finished.", "Save the experiment.", "Savvy experiment.", "Say we experiment.", "See the experiment", "please save it"])
def test_it_is_saved(three, words):
    three.name, three.file = "Another check", None
    assert three.hear(words) == "Another check is saved. It has 3 steps." and three.over


def test_the_page_can_go_on_with_an_experiment_that_exists(make):
    """After "stop listening" the form saves it, and must say which one it replaces."""
    assert make(name="Seal check", steps=["Verify the label"], file="seal-check").draft["file"] == "seal-check"


def test_saving_ends_it_and_what_is_missing_is_said(make, tmp_path):
    spoken = make()
    spoken.hear("Open the main box.")
    assert spoken.hear("Save.") == "What is the name of the experiment?" and not spoken.over
    assert spoken.hear("Seal check.") == "The name is Seal check."
    spoken.hear("Help for step one, lift the lid.")
    assert spoken.hear("Save the experiment.") == "Seal check is saved. It has 1 step." and spoken.over and spoken.saved == "Seal check"
    assert '"help": "Lift the lid."' in (tmp_path / "projects" / "seal-check.json").read_text()
    again = make(name="Seal check", steps=["Verify the label"])
    assert again.hear("Save") == "There is an experiment with this name already. Choose another name, or edit that one." and not again.over
    assert again.hear("Seal check two.") == "The name is Seal check two." and steps(again) == ["Verify the label"]         # the name it asked for
    assert again.hear("Save") == "Seal check two is saved. It has 1 step."
    edited = make(name="Seal check", steps=["Verify the label"], file="seal-check")
    assert edited.hear("Save it.") == "Seal check is saved. It has 1 step."


def test_a_full_disk_is_told_and_nothing_is_lost(make):
    """Silence would sound like success."""
    def save(form):
        raise OSError(28, "No space left on device", "/a/long/path.json")
    spoken = Dictation({"name": "Seal check", "steps": ["Verify the seal"]}, save)
    assert spoken.hear("Save.") == "This could not be saved: No space left on device."
    assert not spoken.over and not spoken.saved and steps(spoken) == ["Verify the seal"]


def test_an_empty_experiment_is_not_saved(make):
    spoken = make(name="Seal check")
    assert spoken.hear("Save.") == "There are no steps yet." and not spoken.over


@pytest.mark.parametrize("words", ["Stop.", "Stop listening."])
def test_it_ends_without_saving(make, words, tmp_path):
    spoken = make(name="Seal check", steps=["Verify the label"])
    assert spoken.hear(words) == "Check the steps on the page and save them." and spoken.over and not spoken.saved and not (tmp_path / "projects").exists()


def test_what_is_too_long_changes_nothing(make):
    spoken = make(steps=["Verify the label"] * 60)
    assert spoken.hear("Close the lid.") == "An experiment has 1 to 60 steps." and len(steps(spoken)) == 60
    for sentence in "Name " + "very " * 40, "very " * 40:       # and then it still waits for a name
        assert spoken.hear(sentence) == "Give the experiment a name of at most 80 characters." and spoken.draft["name"] == ""
    assert spoken.hear("Label check.") == "The name is Label check."
    assert "help text" in spoken.hear("Help for step 1, " + "very " * 80)
    for wrong in (dict(steps=[3]), dict(name=3), dict(steps="Open"), dict(steps=["a"], help=["b", "c"])):
        with pytest.raises(ValueError):
            make(**wrong)
    with pytest.raises(ValueError):
        Dictation(["Open the main box"], print)
