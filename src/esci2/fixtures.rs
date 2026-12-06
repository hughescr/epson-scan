//! Recorded replies from the ES-C320W, shared by the tests of the token codec,
//! the session and the probe. Non-printable bytes are written as `\xNN`.

/// `STAT` reply head (64 bytes requested): 12-byte head plus 13 `#---`.
pub(crate) const STAT_HEAD: &[u8] =
    b"STATx000000C#---#---#---#---#---#---#---#---#---#---#---#---#---";
/// `STAT` data (12 bytes): the feeder is empty.
pub(crate) const STAT_DATA: &[u8] = b"#ERRADF PE  ";
/// `INFO` reply head.
pub(crate) const INFO_HEAD: &[u8] =
    b"INFOx0000130#---#---#---#---#---#---#---#---#---#---#---#---#---";
/// `INFO` data (304 bytes).
pub(crate) const INFO_DATA: &[u8] = b"#ADFTYPEFEED#ADFDPLX1SCN#ADFFORDPF1N#ADFPREF#ADFALGNCNTR#ADFASCN#ADFAREAd850i0001550#ADFAMINd200d200#ADFAMAXd850i0012000#ADFRESOd600#ADFRCVR#ADFOVSNd000d000#ADFCRST#ADFCARD#IMXi0065535i0065535#PRDh008ES-C320W#VERh008ADF 05PB#PRVh01108.10.GF05PB.FY22\x00\x00\x00#DSZi0001536#S/Nh010ZZZZ123456\x00\x00\x02\x00\x00\x00#AFM#DFMd100#EXI";
/// `CAPA` reply head.
pub(crate) const CAPA_HEAD: &[u8] =
    b"CAPAx000016C#---#---#---#---#---#---#---#---#---#---#---#---#---";
/// `CAPA` data (364 bytes).
pub(crate) const CAPA_DATA: &[u8] = b"#ADFDPLX#ADFPEDT#ADFLDF #ADFNSDF#ADFEJCT#ADFCRP #ADFSKEW#ADFOVSN#ADFRSMSLISTd200d300d600#COLLISTC024M008R008G008B008#FMTLISTJPG #JPGRANGd001d100#GMMLISTUG10UG18#GMTLISTRED GRN BLU MONO#CMXLISTUNITUM08#RSMLISTd050d075d100d150d200d240d300d360d400d600#RSSLISTd050d075d100d150d200d240d300d360d400d600#CR2RANGi-000200d200#LAMLISTON  OFF #eDCLISTON  OFF #APLLISTNONEESP ";
/// `FIN ` reply head.
pub(crate) const FIN_HEAD: &[u8] =
    b"FIN x0000000#---#---#---#---#---#---#---#---#---#---#---#---#---";
