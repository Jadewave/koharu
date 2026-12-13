//! How people address each other in each target language. A request carries only the guide of
//! its own language, so covering more languages costs no tokens.

use crate::Language;

/// What the model has to choose when it writes dialogue in `language`. `None` for Vietnamese,
/// whose longer rules are part of the translation prompt itself. The match names every language,
/// so a new one cannot be added without deciding its guide.
pub(crate) const fn guide(language: Language) -> Option<&'static str> {
    use Language as L;
    Some(match language {
        L::Vietnamese => return None,
        L::English => {
            "No formal 'you': carry rank and politeness through word choice, contractions and titles (sir, ma'am, Mr., Ms.). Keep or drop honorifics such as -san the same way everywhere. When the source omits who is meant, take he, she or they from context."
        }
        L::Japanese => {
            "Choose タメ口, です・ます or 尊敬語・謙譲語 by relationship and rank. Fit the first person (私, 僕, 俺, あたし, わし) and sentence endings (よ, ね, ぞ, わ) to each character. Prefer a name, title or nothing to あなた. Use さん, くん, ちゃん, 様, 先輩, 先生 and family words (お兄ちゃん, お姉さん) as the relationship requires."
        }
        L::Korean => {
            "Choose 반말, 해요체 or 합쇼체 by age, rank and closeness, with -시- for honoured subjects. 나 with 반말, 저 when polite. Avoid 당신 in ordinary talk: use a name with 씨 or 님, a title, 선배 or nothing; 너 only to equals or juniors. Women say 오빠, 언니; men say 형, 누나."
        }
        L::ChineseSimplified => {
            "您 to elders, superiors and customers, otherwise 你. Use family words and titles by age and rank (哥, 姐, 叔叔, 老师, 总). In a clearly historical or cultivation setting use 在下, 阁下, 本座, 朕, 师兄, 师妹. Pick 他 or 她 by the person's sex."
        }
        L::ChineseTraditional => {
            "Write Traditional characters. 您 to elders, superiors and customers, otherwise 你. Use family words and titles by age and rank (哥, 姐, 叔叔, 老師, 總). In a clearly historical or cultivation setting use 在下, 閣下, 本座, 朕, 師兄, 師妹. Pick 他 or 她 by the person's sex."
        }
        L::Cantonese => {
            "Write colloquial Cantonese in Traditional characters (我, 你, 佢, 哋, 嘅). Show tone and politeness with final particles (啦, 喎, 啫, 㗎), family words and titles (哥, 姐, 阿sir, 師傅)."
        }
        L::French => {
            "Vous to strangers, superiors and in formal dealings; tu among family, friends, children and peers. Switch only at a clear turning point. Agree adjectives and participles with the sex of the person."
        }
        L::German => {
            "Sie with Herr or Frau and the surname to strangers and superiors; du among family, friends, children and peers. Switch only at a clear turning point."
        }
        L::Spanish => {
            "Tú with vosotros for the familiar (Spain), usted and ustedes for the formal. Agree adjectives with the sex of the person; subject pronouns are usually dropped."
        }
        L::Portuguese => {
            "European Portuguese: tu to close people, você or the name to equals at a distance, o senhor / a senhora to elders and superiors. Agree with the sex of the person, the speaker's own thanks (obrigado, obrigada) included."
        }
        L::BrazilianPortuguese => {
            "Brazilian Portuguese: você for most people, o senhor / a senhora to elders and superiors. Agree with the sex of the person, the speaker's own thanks (obrigado, obrigada) included."
        }
        L::Italian => {
            "Lei to strangers and superiors, tu among family, friends and peers (voi only in historical settings). Agree with the sex of the person; subject pronouns are usually dropped."
        }
        L::Dutch => {
            "U to strangers, elders and superiors; je / jij among family, friends and peers."
        }
        L::Russian => {
            "Вы, with name and patronymic where natural, for the formal; ты for the close, with diminutives. Past-tense verbs and adjectives agree with the sex of speaker and listener."
        }
        L::Ukrainian => {
            "Ви for the formal, ти for the close; use the vocative in address. Past-tense verbs and adjectives agree with the sex of speaker and listener."
        }
        L::Belarusian => {
            "Вы to strangers, elders and superiors (name with patronymic, спадар / спадарыня, or пан / пані in historical settings); ты to family, friends, children, lovers, and in contempt, with diminutive names. Past-tense verbs and adjectives agree with the sex of speaker and listener."
        }
        L::Bulgarian => {
            "Вие for the formal, ти for the close. Adjectives and participles agree with the sex of the person."
        }
        L::Polish => {
            "Pan / Pani with third-person verbs for the formal, ty for the close; use the vocative in address. Past-tense verbs agree with the sex of speaker and listener."
        }
        L::Czech => {
            "Vykání (vy) for the formal, tykání (ty) for the close; use the vocative in address. Past-tense verbs agree with the sex of speaker and listener."
        }
        L::Hungarian => {
            "Ön or maga with third-person verbs for the formal, te for the close. No grammatical sex: name the person when 'ő' would be unclear."
        }
        L::Turkish => {
            "Siz for the formal, sen for the close. Use the first name with Bey or Hanım, and abi, abla, hocam where they fit."
        }
        L::Kazakh => {
            "Сіз for the formal, сен for the close, juniors or hostility; a change between them is a change in the relationship. Аға to older men, апа or әпке to older women, іні to a younger brother; хан, батыр after names in historical settings."
        }
        L::Uyghur => {
            "سىز is the standard polite 'you', سەن for the close, children or contempt, سىلى for great respect, ئۆزلىرى for royalty. After names: ئاكا (older man), ھەدە or ئاچا (older woman), ئۇكا, سىڭىل (younger brother, sister), بەگ, خان for rank."
        }
        L::Mongolian => {
            "Та for elders, superiors and strangers, чи for the close, juniors or hostility. Гуай after the name of a respected elder, ах and эгч to older people, дүү to younger ones; хаан, ноён, хатан in historical settings."
        }
        L::Tibetan => {
            "Honorific speech (ཞེ་ས་) changes nouns and verbs as well as pronouns: ཁྱེད་རང and ཁོང for respected people, ཁྱོད, ཁོ, མོ for the close, juniors or contempt, སྐུ་ཉིད for high lamas and royalty. ལགས after a name or title shows respect."
        }
        L::Arabic => {
            "Modern Standard Arabic unless the setting asks otherwise. Inflect pronouns and verbs for the sex and number of the listener (أنتَ, أنتِ, أنتم); show respect with حضرتك, سيدي, سيدتي."
        }
        L::Hebrew => {
            "Inflect verbs, adjectives and 'you' for the sex and number of speaker and listener; show respect by wording and titles."
        }
        L::Persian => {
            "Natural spoken Persian in dialogue: شما with plural verbs for the formal, تو for the close; آقا, خانم and جان where they fit."
        }
        L::Urdu => {
            "آپ for respect, تم for familiar, تو only for great intimacy or contempt. Verbs agree with the sex of speaker and listener; use صاحب, جی, بھائی, باجی."
        }
        L::Hindi => {
            "आप for respect, तुम for familiar, तू only for great intimacy or contempt. Verbs agree with the sex of speaker and listener; use जी, भैया, दीदी."
        }
        L::Bengali => {
            "আপনি for respect, তুমি for familiar, তুই for great intimacy or contempt; দাদা, দিদি and other kin words as fit."
        }
        L::Gujarati => {
            "તમે or આપ for respect, તું for the close or juniors. Verbs and adjectives agree in gender; ભાઈ, બેન as fit."
        }
        L::Marathi => {
            "आपण or तुम्ही for respect, तू for the close or juniors. Verbs agree with sex; दादा, ताई as fit."
        }
        L::Telugu => {
            "మీరు for respect, నువ్వు for the close or juniors; గారు after names, అన్న, అక్క as fit."
        }
        L::Tamil => {
            "நீங்கள் for respect, நீ for the close or juniors, with matching verb endings; அண்ணா, அக்கா as fit."
        }
        L::Thai => {
            "Self word by sex and closeness: ผม (men), ฉัน, ดิฉัน (formal women), หนู (to elders), เรา, กู (crude), ข้า (historical). 'You': คุณ, เธอ, นาย, เจ้า, มึง. พี่, น้อง, คุณ before names; ฝ่าบาท to royalty. Particles follow the speaker's sex: ครับ (men), ค่ะ / คะ (women); นะ, จ้ะ soften, วะ is crude."
        }
        L::Khmer => {
            "Choose by age, rank and closeness: ខ្ញុំ, អ្នក when neutral; លោក, លោកស្រី for respect; អញ, ឯង only among intimates or in anger; បង, ប្អូន, ពូ, មីង, តា, យាយ as in a family. គាត់ respects, វា belittles. Polite បាទ (men), ចាស (women). Monks and royalty have their own words (ព្រះអង្គ)."
        }
        L::Burmese => {
            "Self word and politeness follow the speaker's sex: ကျွန်တော် and ခင်ဗျား for men, ကျွန်မ and ရှင် for women; ငါ, နင်, မင်း among close people, to juniors or in anger. Titles before names: ဦး, ဒေါ် (elders), ကို, မ (peers), မောင် (younger man); ဆရာ to teachers, ဆရာတော် to senior monks."
        }
        L::Indonesian => {
            "Aku and kamu among close people, saya with Bapak / Pak, Ibu / Bu, Mas, Mbak or Kak for politeness, beliau of respected third persons; Anda is rare in speech; gue and lo only for Jakarta slang that fits. In court settings: hamba, patik, tuanku."
        }
        L::Malay => {
            "Aku with kau or awak among close people, saya with encik, puan, cik, abang or kakak for politeness, beliau of respected third persons; anda is rare in speech. In court settings: beta, hamba, patik, tuanku."
        }
        L::Filipino => {
            "Ikaw / ka among equals and to juniors; kayo (and sila of a third person) with po or ho to elders and superiors. Kuya, ate, tito, tita, lolo, lola by age; sir, ma'am at work; don, doña, señorita in colonial settings."
        }
    })
}

/// What the words of a source language say about who is speaking to whom, for a translation
/// into Vietnamese. Japanese, Korean and Chinese have theirs in the translation prompt.
const fn vietnamese_cues(source: Language) -> Option<&'static str> {
    use Language as L;
    Some(match source {
        L::Thai => {
            "Thai: ผม male; ดิฉัน formal female; หนู a junior to an elder; กู/มึง 'tao/mày'; ข้า/เจ้า historical 'ta/ngươi'; พี่ 'anh/chị', น้อง 'em', ไอ้/อี before a name 'thằng/con'. ครับ (man) and ค่ะ/คะ (woman) show sex and politeness; วะ is crude."
        }
        L::Khmer => {
            "Khmer: បង 'anh/chị', ប្អូន 'em', ពូ 'chú', មីង 'cô/dì', តា 'ông', យាយ 'bà'; អញ/ឯង 'tao/mày'; លោក/លោកស្រី 'ông/bà/thầy/cô'; គាត់ respectful, វា 'nó/hắn'; ព្រះអង្គ royalty or high monks; បាទ a man speaking, ចាស a woman."
        }
        L::Burmese => {
            "Burmese: ကျွန်တော်/ခင်ဗျား a man speaking, ကျွန်မ/ရှင် a woman; ငါ/နင်/မင်း familiar or rude 'tao/mày' or 'ta/ngươi'. Before names: ဦး 'ông/chú/bác', ဒေါ် 'bà/cô', ကို 'anh', မ 'chị/cô', မောင် a younger man; ဆရာ 'thầy', ဆရာတော် a senior monk."
        }
        L::Tibetan => {
            "Tibetan: honorific pronouns and verbs (ཁྱེད་རང, ཁོང, ཕེབས, བཞེས) call for a respectful register ('ngài'); ཁྱོད is 'ngươi/mày/em'; ཁོ 'hắn' male, མོ 'cô ta' female; ལགས after a name or title shows respect; སྐུ་ཉིད for high lamas or royalty."
        }
        L::Uyghur => {
            "Uyghur: سەن familiar or contempt, سىز polite, سىلى and ئۆزلىرى great respect. After names: ئاكا 'anh', ھەدە/ئاچا 'chị', ئۇكا/سىڭىل 'em', بەگ/خان a title of rank. ئۇ has no sex: take it from the story."
        }
        L::Kazakh => {
            "Kazakh: сен familiar or hostile, сіз polite; a switch between them changes the Vietnamese pair. аға 'anh', апа/әпке 'chị', іні 'em trai'; an -еке name is a respectful address to an older man. ол has no sex: take it from the story."
        }
        L::Mongolian => {
            "Mongolian: чи familiar or hostile, та polite; a switch between them changes the Vietnamese pair. гуай after a name is deep respect ('cụ/ngài/bác'); ах 'anh', эгч 'chị', дүү 'em'; ноён lord, хатан lady. тэр has no sex: take it from the story."
        }
        L::Belarusian => {
            "Belarusian: ты familiar or contemptuous, вы polite. Name with patronymic, спадар/спадарыня or пан/пані are formal ('ông/bà/ngài/tiểu thư'); diminutive names are intimate, never 'ngài'. Past-tense endings show the sex of speaker and listener."
        }
        L::Indonesian | L::Malay => {
            "Indonesian or Malay: saya/Anda polite; aku with kamu, kau or awak familiar; gue/lo casual youth speech; beliau respected 'ông ấy/bà ấy'. Pak/Encik, Bu/Puan, Mas/Abang, Mbak/Kak, Dik show age and sex. beta, hamba, patik, tuanku are court speech. dia has no sex: take it from the story."
        }
        L::Filipino => {
            "Filipino: po/ho, kayo or sila for one person mean the speaker looks up to the listener, so never render them as equals; ikaw/ka familiar. kuya 'anh', ate 'chị', tito/tita 'chú/cô', lolo/lola 'ông/bà'. siya has no sex: take it from the story."
        }
        _ => return None,
    })
}

/// The language of the lines, among those with cues above: by its script or its letters, and
/// for those in Latin letters by at least two of their everyday words. The request seldom
/// names its source language.
fn detect_source(lines: &[String]) -> Option<Language> {
    let text = lines.join(" ").to_lowercase();
    let holds = |from: char, to: char| text.chars().any(|c| (from..=to).contains(&c));
    let any = |letters: &str| text.chars().any(|c| letters.contains(c));
    if holds('\u{0E01}', '\u{0E5B}') {
        Some(Language::Thai)
    } else if holds('\u{1780}', '\u{17FF}') {
        Some(Language::Khmer)
    } else if holds('\u{1000}', '\u{109F}') {
        Some(Language::Burmese)
    } else if holds('\u{0F00}', '\u{0FFF}') {
        Some(Language::Tibetan)
    } else if any("ەۇۆۈې") {
        Some(Language::Uyghur)
    } else if any("ў") {
        Some(Language::Belarusian)
    } else if any("қғұһә") {
        Some(Language::Kazakh)
    } else if any("өү") {
        Some(Language::Mongolian)
    } else {
        let words: std::collections::HashSet<&str> =
            text.split(|c: char| !c.is_alphabetic()).collect();
        let known = |list: &[&str]| list.iter().filter(|word| words.contains(*word)).count() >= 2;
        if known(&["ang", "ng", "mga", "po", "ako", "ikaw", "hindi", "siya"]) {
            Some(Language::Filipino)
        } else if known(&[
            "yang", "saya", "aku", "kamu", "tidak", "tak", "dia", "ini", "itu",
        ]) {
            Some(Language::Indonesian)
        } else {
            None
        }
    }
}

/// The cues of the source of a request, for a translation into `target`.
pub(crate) fn source_cues(
    target: Language,
    source: Option<Language>,
    lines: &[String],
) -> Option<&'static str> {
    if target != Language::Vietnamese {
        return None;
    }
    vietnamese_cues(source.or_else(|| detect_source(lines))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_language_but_vietnamese_has_a_short_guide_of_its_own() {
        let mut seen = std::collections::HashSet::new();
        for &language in Language::ALL {
            match guide(language) {
                Some(text) => {
                    assert!(text.len() < 1000, "{language}: {}", text.len());
                    assert!(seen.insert(text), "{language} repeats a guide");
                }
                None => assert_eq!(language, Language::Vietnamese),
            }
        }
    }

    #[test]
    fn the_source_is_recognised_from_the_lines() {
        for (line, language) in [
            ("พี่ครับ", Language::Thai),
            ("បងទៅណា", Language::Khmer),
            ("ခင်ဗျား", Language::Burmese),
            ("ཁྱེད་རང", Language::Tibetan),
            ("سەن كىم", Language::Uyghur),
            ("Ты быў там", Language::Belarusian),
            ("Сіз қайдасыз", Language::Kazakh),
            ("Та хөөрхөн үү", Language::Mongolian),
            ("Hindi ko po alam", Language::Filipino),
            ("Aku tidak tahu", Language::Indonesian),
        ] {
            assert_eq!(detect_source(&[line.to_owned()]), Some(language), "{line}");
        }
        for line in ["I don't know", "知らない", "몰라", "Я не знаю", "لا أعرف"]
        {
            assert_eq!(detect_source(&[line.to_owned()]), None, "{line}");
        }
    }

    #[test]
    fn cues_are_for_vietnamese_only() {
        let lines = ["พี่ครับ".to_owned()];
        assert!(
            source_cues(Language::Vietnamese, None, &lines).is_some_and(|c| c.starts_with("Thai"))
        );
        assert!(source_cues(Language::English, None, &lines).is_none());
    }
}
