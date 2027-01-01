using Godot;
using LexNinja2.LexNinja2Code.Api.Extensions;
using STS2RitsuLib.Scaffolding.Characters;
using STS2RitsuLib.Scaffolding.Content;
using STS2RitsuLib.Utils;

namespace LexNinja2.LexNinja2Code.Character;

public class LexNinja2CardPool : TypeListCardPoolModel, IModColorfulPhilosophersCardPool
{
    public override string Title => LexNinja2.CharacterId; //This is not a display name.
    public override string EnergyColorName => LexNinja2.CharacterId;

    public override string BigEnergyIconPath => LexNinja2.BigEnergyIconPath;
    public override string TextEnergyIconPath => LexNinja2.EnergyIconPath;

    public override Material? PoolFrameMaterial => null;

    public override Color DeckEntryCardColor => LexNinja2.Color;

    public override bool IsColorless => false;
}
