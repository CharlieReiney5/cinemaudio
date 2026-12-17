from pathlib import Path

import pytest

from cinemaudio.config import CONFIG_FILE, ConfigError, Project, write_template


def test_example_project_loads(project: Project, project_dir: Path) -> None:
    config = project.config
    assert config.project.title == "A Scandal in Bohemia"
    assert config.cast.first_person == "watson"
    assert config.cast.characters["holmes"].names == ["Sherlock Holmes", "Mr. Holmes", "Holmes"]
    assert config.mix.target_lufs == -16
    assert project.source_path.is_file()
    assert project.build_dir == project_dir.resolve() / "build"
    assert project.state_dir.name == ".cinemaudio"
    assert project.cache_dir.parent == project.state_dir
    assert project.slug == "a-scandal-in-bohemia"


def test_template_round_trip(tmp_path: Path) -> None:
    source = tmp_path / "books" / "story.txt"
    source.parent.mkdir()
    source.write_text("Once.")
    path = write_template(tmp_path / "proj", title='The "Quoted" Tale', source=source)
    project = Project.load(tmp_path / "proj")
    assert project.config.project.title == 'The "Quoted" Tale'
    assert project.source_path == source.resolve()
    assert project.config.providers.voice == "kokoro"
    with pytest.raises(ConfigError, match="already exists"):
        write_template(tmp_path / "proj", title="Again", source=source)
    assert path.name == CONFIG_FILE


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("[project]\ntitle = 'x'\n", "source"),
        ("[project\n", "cinemaudio.toml"),
        (
            "[project]\ntitle='x'\n[source]\npath='a.txt'\n[cast]\nfirst_person='watson'\n",
            "first_person 'watson' isn't in cast.characters",
        ),
        (
            "[project]\ntitle='x'\n[source]\npath='a.txt'\n[cast.characters.narrator]\nname='N'\n",
            "reserved character ids: narrator",
        ),
        ("[project]\ntitle='x'\ncolour='red'\n[source]\npath='a.txt'\n", "colour"),
    ],
)
def test_bad_configs_are_one_clear_error(tmp_path: Path, body: str, message: str) -> None:
    (tmp_path / CONFIG_FILE).write_text(body)
    with pytest.raises(ConfigError, match=message):
        Project.load(tmp_path)


def test_missing_config(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cinemaudio init"):
        Project.load(tmp_path)
