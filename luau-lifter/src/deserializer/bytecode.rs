use nom::{IResult, bytes::complete::take, number::complete::le_u8};

use super::chunk::Chunk;

#[derive(Debug)]
pub enum Bytecode<'a> {
    Error(String),
    Chunk(Chunk<'a>),
}

impl<'a> Bytecode<'a> {
    pub fn parse(input: &'a [u8], encode_key: u8) -> IResult<&'a [u8], Self> {
        let (input, status_code) = le_u8(input)?;
        match status_code {
            0 => {
                let (input, error_msg) = take(input.len())(input)?;
                Ok((
                    input,
                    Bytecode::Error(String::from_utf8_lossy(error_msg).to_string()),
                ))
            }
            4..=14 => {
                let (input, chunk) = Chunk::parse(input, encode_key, status_code)?;
                Ok((input, Bytecode::Chunk(chunk)))
            }
            _ => Err(nom::Err::Failure(nom::error::Error::new(
                input,
                nom::error::ErrorKind::Verify,
            ))),
        }
    }
}
