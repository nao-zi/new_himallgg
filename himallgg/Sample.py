class Sample:

    def __init__(self, vid, speaker, label, text, audio, visual,
                 face=None, sentence=None):
        self.vid = vid
        self.speaker = speaker
        self.label = label
        self.text = text
        self.audio = audio
        self.visual = visual
        self.face = face if face is not None else []
        self.sentence = sentence if sentence is not None else []
