"""Listener-style candidate prose; gated by selected/retained energy and within-band state changes."""
SH_TRAIN=(
    "In the second clip, bits of the sound drop back and come through again while detail right beside them stays present.",
    "Parts of the sound thin out in patches. Other detail in the same range carries on around them.",
    "The detail comes through unevenly in the second version. One part fades back while the sound around it is still there.",
    "Some details keep slipping out and returning. The neighboring parts are still present when that happens.",
    "The processed sound has little gaps in its texture, with pieces of the surrounding sound coming through on either side.",
    "Some parts go quiet and then fill back in. Other detail in the same range carries through those dips.",
    "Pieces of the sound are missing in patches. Nearby details still come through, so the thinning has an uneven shape.",
    "The second clip loses bits of detail here and there. The rest of the sound in that range continues around them.",
    "There are dips in individual parts of the sound. The details beside those dips carry on.",
    "Some details come and go in the processed clip while others close to them stay present.",
    "The texture is patchier in the second clip. Some details recede and return among others that keep coming through.",
    "There are gaps where individual details were present in the reference. Sound on either side of those gaps still comes through.",
    "Parts of the sound briefly thin out. Nearby details remain in place as those parts come back.",
    "The sound breaks up in small patches, with some detail dipping away and other parts beside it still present.",
    "Details that held together in the reference drop away in separate patches in the second clip. Other detail carries through between them.",
    "The processed clip has parts that fade in and out of the surrounding sound. Nearby details remain present through those changes.",
)
SH_DEV=(
    "The second version has gaps among details that were together in the reference. Other details in the same range carry on.",
    "Individual parts recede and come back, leaving patches of thinner sound alongside detail that stays present.",
    "There are pieces missing from the texture in the processed version. The surrounding detail is still there.",
    "Parts of the sound dip away at different moments while details close to them keep coming through.",
)
LP_TRAIN=(
    "The top end rolls away in the second clip. The lower part keeps its body.",
    "The brightest edge is softened across the top, while the body of the sound remains much the same.",
    "The upper end fades out, leaving the sound less bright. The lower range stays much as it was.",
    "The processed clip loses some of its very high detail across the top. The lower part carries through.",
    "The highest part of the sound is rolled back, with the body below it still in place.",
    "There is less at the very top in the second version. The lower range keeps its shape.",
)
LP_DEV=("The high end rolls off across the top of the processed clip while the lower body stays in place.",
        "The brightest part fades toward the top. There is little change lower down.")
ID_TRAIN=("The two clips contain exactly the same sound.","Everything in the reference carries over unchanged.","The second version matches the reference from start to finish.","Both clips are identical.")
ID_DEV=("The sound is unchanged between the two clips.","The processed version is an exact match for the reference.")
