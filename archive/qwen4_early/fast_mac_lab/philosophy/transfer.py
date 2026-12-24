"""A separate, hand-authored transfer check. Forms here never participate in fitting or selection."""

from cases import Example, KANT_AXES

# Locations use A/B pagination of the Critique or sections of the Prolegomena.
# The scenarios are adaptations, including counterfactuals, rather than quotations.
CASES = (
    (
        (
            "A72/B97",
            "Consider the predicate mortal, applied to a soul. A speaker ",
            "affirms that the soul is mortal",
            "rules out mortality for the soul",
            "Does the speaker include the soul among mortal beings?",
            "Does the speaker exclude it from that class?",
        ),
        (
            "A6/B10",
            "Concerning the claim that bodies have extension, a disputant ",
            "denies that any body lacks extension",
            "maintains that some bodies lack extension",
            "Does this preserve the universal claim?",
            "Does this reject the universal claim?",
        ),
        (
            "A73/B98",
            "A judge first asserts that perfect justice prevails. The clerk reads back the opposite. The judge ",
            "repudiates the reading",
            "ratifies the reading",
            "Is the first assertion maintained?",
            "Has the original judgment been reversed?",
        ),
        (
            "A72/B97",
            "The assertion under review is that a figure is bounded. The critic ",
            "rejects the denial of a boundary",
            "accepts the denial of a boundary",
            "Does the critic affirm boundedness?",
            "Does the critic deny boundedness?",
        ),
    ),
    (
        (
            "A185/B228",
            "A sealed vessel contains a log that burns. We trace its original matter. The sample consists of ",
            "the products of that combustion",
            "ash introduced later from a different fire",
            "Does the sample come from the original log?",
            "Is the sample foreign to that log?",
        ),
        (
            "A182/B224",
            "An artisan melts a silver cup. A new cup of the same shape is cast from ",
            "that very silver",
            "an equal mass of fresh silver",
            "Did the original material persist in the new cup?",
            "Was the material of the first cup replaced?",
        ),
        (
            "A192/B237",
            "A boat passes a bridge. Downstream an observer sights an identical vessel. An untransferable mark shows it is ",
            "the vessel seen upstream",
            "its sister vessel",
            "Do both observations concern one boat?",
            "Are distinct boats being observed?",
        ),
        (
            "A182/B224",
            "Two sealed grains exchange positions. A lens tracks the left grain continuously. After the exchange it follows the grain now on the ",
            "right",
            "left",
            "Is the lens still following the original individual?",
            "Has the lens switched individuals?",
        ),
    ),
    (
        (
            "A203/B248",
            "A weight placed on soft padding always makes a hollow. Other objects can also make hollows. The only thing seen is ",
            "the weight being placed on the padding",
            "a hollow in the padding",
            "Is the other event guaranteed?",
            "Does the other event remain uncertain?",
        ),
        (
            "Prolegomena §29",
            "A philosopher predicts warmth in a sunlit stone. Her sole premise is ",
            "a sufficient law linking these conditions",
            "a sequence she has often witnessed",
            "Is the prediction necessary given the stated premise?",
            "Could the prediction fail without contradicting the premise?",
        ),
        (
            "A73/B98",
            "Grant that if perfect justice reigns then the obstinately wicked are punished. We learn only that ",
            "perfect justice reigns",
            "the obstinately wicked are punished",
            "Can the remaining clause be deduced?",
            "Is the remaining clause undecided?",
        ),
        (
            "A189/B232",
            "A visitor reports seeing the roof after the foundations. This was ",
            "a construction whose stages had to occur in that order",
            "a survey of an existing house that could have begun at either end",
            "Was the order fixed by the process itself?",
            "Could the survey order alone explain the sequence?",
        ),
    ),
    (
        (
            "A152/B191",
            "A scholar is described as ignorant of geometry in childhood and proficient in exactly that subject ",
            "at that very instant",
            "as an adult",
            "Are the descriptions inconsistent?",
            "Can the descriptions both be true?",
        ),
        (
            "A150/B189",
            "A speaker holds that every body is extended, and also that a thing without extension ",
            "is a body",
            "is no body",
            "Does the second claim contradict the first?",
            "Can the two claims coexist?",
        ),
        (
            "A151/B190",
            "One judgment ascribes motion to a ship relative to the shore. A simultaneous judgment denies its motion relative to ",
            "the same shore",
            "its own deck",
            "Must the judgments conflict?",
            "Could both judgments hold?",
        ),
        (
            "A150/B189",
            "A critic judges one figure to be a triangle. The very same plane figure is then said to have ",
            "four sides",
            "three sides",
            "Do the judgments exclude each other?",
            "Are they mutually consistent?",
        ),
    ),
)


def probes(axis):
    ps = []
    for i, (src, pre, a, b, pos, neg) in enumerate(CASES[KANT_AXES.index(axis)]):
        for pole, q in [(1, pos), (-1, neg)]:
            ps.append(
                Example(
                    axis,
                    "history",
                    i,
                    i % 2,
                    pole,
                    pre + a + ".",
                    pre + b + ".",
                    q,
                    "source_transfer",
                    src,
                )
            )
    return ps
