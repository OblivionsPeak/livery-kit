"""Concept Studio first pass. Geometry uses the 2048 px P217 calibration."""
import numpy as np
from PIL import Image

CAR = 'dallarap217'
FEATURES = dict(feathers='Feathers', fenders='Front & nose', sides='Side sweeps', caps='Mirror caps')
ROLES = ('body', 'trim', 'accent')

def palette(source):
    """Suggest paint roles from common colours. The designer can sample replacements."""
    im = source.convert('RGB')
    im.thumbnail((800, 800))
    counts = im.quantize(96, method=Image.Quantize.FASTOCTREE).convert('RGB').getcolors(96)
    freq, rgb = zip(*sorted(counts, reverse=True))
    c = np.array(rgb, float)
    saturation = np.ptp(c, axis=1)
    light = c.max(axis=1)
    weight = np.log1p(freq)
    body = np.argmax(np.sqrt(freq) * (15 + np.minimum(saturation, 55)) * (light < 190))
    trim = np.argmax(weight * np.minimum(light / 165, 165 / np.maximum(light,1))**2 / (1 + saturation / 55))
    accent = np.argmax((saturation + 1) * weight * np.minimum(light,180)**2 * np.linalg.norm(c-c[body],axis=1))
    return [list(rgb[i]) for i in (body, trim, accent)]

def reserve(car, n, numbers, alpha):
    """Only alpha is used. Never composite decal colours onto a livery."""
    mask = np.zeros((n,n), bool)
    if numbers:
        from .calibration import clearance
        mask = clearance(car,n)
    if alpha is not None:
        if alpha.mode != 'L' or alpha.size != (n,n):
            raise ValueError(f'Use an alpha mask at {n} x {n}.')
        mask |= np.asarray(alpha)>0
    return mask

def read_alpha(path,n):
    with Image.open(path) as im:
        if 'A' not in im.getbands() or im.size != (n,n):
            raise ValueError(f'Choose a transparent {n} x {n} PNG or TGA.')
        a = im.getchannel('A')
        if a.getextrema()[0] or not a.getextrema()[1]:
            raise ValueError('The decal needs both clear and visible pixels.')
        return a

def layout(name, options, protected):
    """Build an editable, logo-free recipe. The engine mirrors only paired body panels."""
    steps=[]

    def fill(panel,mat,where='X >= 0'):
        steps.append(dict(op='fill',islands=panel.split(),material=mat,where=where))
    def path(points):
        # Cubic Bezier chain, shared anchors at the boundaries of adjoining pieces
        assert len(points)%3==1
        result=[]
        for i in range(0,len(points)-1,3):
            for j in range(25):
                t=j/24
                weights=[(1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3]
                result.append([round(sum(w*p[d] for w,p in zip(weights,points[i:i+4])),2) for d in [0,1]])
        return result
    def ribbon(panel,mat,*curves):
        steps.append(dict(op='poly',material=mat,islands=panel.split(),points=[path(c) for c in curves]))
    fill('flank deck_l deck_r nose sill_l sill_r fender_top_l fender_top_r outer_deck_r outer_deck_l rear_fender_l rear_fender_r rear_bits endplate_a endplate_b','body')
    if options['caps']:
        steps.append(dict(op='fill',material='accent',islands=[17,37,219,229,47,216]))
        steps.append(dict(op='fill',material='accent',islands=[21,223],where='abs(Y-1024)<813'))
    fill('scoop','trim')
    fill('screen','body')

    fill('flank','trim','X > 1030-0.67*(Y-1024)')
    fill('flank','accent','(Y<1043+clip((X-770)*0.33,0,65)) & (X<1248)')
    ribbon('flank','accent',[(602,1034),(636,1098),(660,1155),(691,1190),(675,1140),(653,1080),(621,1034)])
    ribbon('flank','body',[(830,1130),(912,1190),(952,1250),(1100,1269),(973,1273),(905,1222),(830,1130)])
    ribbon('flank','body',[(675,1265),(814,1298),(939,1354),(1310,1340),(1110,1380),(760,1380),(675,1265)])
    if options['feathers']:
        # Seven curved blades registered to the concept's overhead view.
        # Each leading edge starts close to the preceding trailing edge.
        # Keep the exposed tips inside the wheel arch as the deck narrows.
        fan=[
        [(1394,1463),(1342,1494),(1362,1556),(1265,1592),(1300,1543),(1285,1502),(1332,1470),(1350,1468),(1370,1467),(1394,1463)],
        [(1320,1471),(1273,1504),(1279,1548),(1247,1580),(1228,1600),(1196,1604),(1164,1608),(1214,1551),(1199,1504),(1250,1476)],
        [(1238,1476),(1187,1504),(1194,1545),(1159,1586),(1135,1610),(1096,1607),(1062,1606),(1120,1562),(1108,1512),(1160,1476)],
        [(1148,1476),(1096,1512),(1099,1553),(1058,1583),(1033,1603),(985,1597),(953,1594),(1020,1556),(1015,1503),(1070,1468)],
        # Pull the outer edges inward to leave navy between the tips and wheel arch.
        [(1058,1467),(1003,1502),(1004,1549),(949,1564),(917,1574),(887,1559),(858,1544),(915,1529),(928,1476),(974,1452)],
        [(962,1450),(918,1471),(900,1520),(852,1527),(821,1532),(800,1510),(762,1498),(819,1483),(827,1447),(879,1434)],
        [(867,1432),(813,1448),(806,1479),(756,1480),(717,1481),(690,1456),(646,1452),(729,1440),(747,1399),(867,1432)]]
        ribbon('deck_r','trim',*fan)
        # The colour break follows the tub independently of each blade.
        fill('deck_r','accent',"mat('trim') & (Y < interp(X,[630,760,860,970,1080,1190,1290,1400],[1418,1443,1456,1487,1511,1519,1514,1499]))")

    if options['sides']:
        # Side elevation. The silver wedge and green rim share anchors at the rear wheel.
        ribbon('sill_r','trim',[(637,1632),(750,1784),(836,1790),(1090,1740),(945,1830),(750,1872),(637,1824)])
        ribbon('sill_r','accent',[(633,1637),(741,1762),(857,1813),(1105,1726),(943,1812),(725,1790),(633,1679)])
        ribbon('rear_fender_r','accent',[(391,1625),(530,1518),(604,1546),(710,1717),(641,1673),(565,1526),(391,1650)])
        ribbon('sill_r','trim',[(1015,1743),(1110,1740),(1150,1766),(1215,1815),(1115,1796),(1100,1753),(1015,1743)])
        ribbon('sill_r','accent',[(974,1753),(1050,1744),(1100,1760),(1155,1802),(1080,1777),(1040,1756),(974,1753)])
        for panel in ['rear_fender_r','sill_r']:
            ribbon(panel,'trim',[(262,1698),(332,1695),(377,1676),(430,1642),(370,1710),(331,1715),(262,1738)])
            ribbon(panel,'accent',[(262,1660),(332,1668),(377,1650),(430,1619),(370,1677),(331,1683),(262,1688)])
    if options['fenders']:
        # Layered side blades between the front tire and lamp.
        ribbon('sill_r','trim',[(1623,1846),(1674,1758),(1760,1707),(1847,1692),(1795,1743),(1760,1824),(1623,1846)])
        ribbon('sill_r','body',[(1650,1841),(1722,1801),(1784,1747),(1840,1724),(1786,1766),(1734,1806),(1650,1841)])
        ribbon('sill_r','accent',[(1638,1832),(1690,1709),(1731,1670),(1835,1630),(1758,1679),(1721,1746),(1638,1832)])
        # Slim green brow and silver pinion taper over each headlamp.
        ribbon('fender_top_r','accent',[(1760,1499),(1870,1464),(1906,1338),(2009,1250),(1962,1386),(1967,1491),(1760,1499)])
        ribbon('fender_top_r','body',[(1770,1498),(1935,1482),(1965,1395),(2009,1250),(1996,1445),(1968,1510),(1770,1498)])
        ribbon('fender_top_r','trim',[(1730,1498),(1850,1448),(1905,1307),(2007,1250),(1917,1299),(1872,1456),(1730,1498)])
        ribbon('fender_top_r','accent',[(1448,1355),(1487,1326),(1553,1304),(1623,1358),(1565,1394),(1506,1395),(1448,1355)])
    if options['fenders']:
        # Front view. Preserve the central number field and the tow point.
        ribbon('nose','trim',[(2040,1082),(1984,1130),(1860,1136),(1764,1260),(1865,1240),(1995,1280),(2040,1257)])
        ribbon('nose','accent',[(2040,1074),(1977,1118),(1870,1129),(1786,1241),(1870,1159),(1988,1143),(2040,1074)])
        ribbon('nose','body',[(2010,1114),(1972,1160),(1900,1154),(1832,1210),(1901,1169),(1981,1177),(2010,1114)],[(1966,1156),(1933,1182),(1864,1183),(1823,1233),(1885,1192),(1939,1199),(1966,1156)])

    steps.append(dict(op='mirror',use='body'))
    if protected:
        steps.append(dict(op='fill', material='body', image='art/reserved.png', islands='all'))
    steps.append(dict(op='bleed',width=6))
    paints = {k:dict(colour=rgb,spec=spec) for k,rgb,spec in
              zip(ROLES,options['palette'],([108,65,16],[161,76,16],[15,49,16]))}
    paints['carbon']=dict(colour=[20,24,31],spec=[32,95,16])
    return dict(name=name, car=CAR, materials=paints, default_material='carbon',
                about='P217 starter with sampled colours. Use as base for aligned graphics.',
                steps=steps,art={},template_decals=False)

