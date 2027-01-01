using System.Collections.Generic;
using Godot;
using LexNinja2.LexNinja2Code.Api.Extensions;
using LexNinja2.LexNinja2Code.Api.Interface;
using MegaCrit.Sts2.Core.Entities.Characters;
using MegaCrit.Sts2.Core.Nodes.Combat;
using STS2RitsuLib.Interop.AutoRegistration;
using STS2RitsuLib.Scaffolding.Characters;
using STS2RitsuLib.Scaffolding.Content;
using STS2RitsuLib.Scaffolding.Godot;

namespace LexNinja2.LexNinja2Code.Character;

[RegisterCharacter]
public class LexNinja2
    : ModCharacterTemplate<LexNinja2CardPool, LexNinja2RelicPool, LexNinja2PotionPool>,
        ILexKelaPlayer
{
    public const string CharacterId = "LexNinja2";
    public static readonly Color Color = new("252525");
    public const string EnergyIconPath =
        "res://LexNinja2/images/charui/energy_icons/ninja_energy.png";
    public const string BigEnergyIconPath =
        "res://LexNinja2/images/charui/energy_icons/ninja_energy_big.png";

    public override Color NameColor => Color;
    public override Color EnergyLabelOutlineColor => Color;
    public override Color MapDrawingColor => Color;

    public override CharacterGender Gender => CharacterGender.Masculine;
    public override int StartingHp => 68;
    public override int StartingGold => 99;

    public override CharacterAssetProfile AssetProfile => new();
    public override float AttackAnimDelay => 0f;
    public override float CastAnimDelay => 0f;
    public override bool RequiresEpochAndTimeline => false;
    protected override NCreatureVisuals? TryCreateCreatureVisuals() => null;
    public override List<string> GetArchitectAttackVfx() => [];
}
